//! Issue `#1425`: `0-ULP` Lossless `ExpPack` Exponent-Plane BF16 KV Snapshot Codec.
//!
//! Clean-room zero-dependency implementation backed by Lean 4 proofs in
//! `spec/LeanSonic/Proofs/ExpPackKv1425.lean`:
//! - `exppack_rotr16_rotl16_id_1425`: `rotr16(rotl16(x, 1), 1) == x` for all `65,536` `u16` patterns
//! - `exppack_exp_plane_exact_1425`: high byte of `rotl16(x, 1)` is the pure 8-bit BF16 exponent
//! - `exppack_non_expansion_bound_1425`: `wire_bytes <= 2 * N + 12` per chunk (`CONST`/`HUFF`/`RAW`)
//! - `exppack_bounds_check_safe_1425`: fail-closed slice bounds validation (`0` panics / `0` OOB)
//!
//! Architecture inspired by `ashhart/TensorFold` (Apache-2.0, commit `22999318e6`); implemented
//! from scratch in pure Rust with length-limited (`<= 10`-bit) canonical Huffman 10-bit LUT
//! decoding and multi-thread chunk parallelism via `std::thread::scope`.

use crate::generated_low_ir::{
    exppack_max_compressed_bytes_1425_ir, exppack_select_chunk_mode_1425_ir,
    exppack_validate_chunk_bounds_1425_ir,
};
use crate::generated_spec::{
    EXPPACK_CHUNK_ELEMS_1425_SSOT, EXPPACK_CHUNK_HEADER_BYTES_1425_SSOT,
    EXPPACK_LUT_SIZE_1425_SSOT, EXPPACK_MAGIC_1425_SSOT, EXPPACK_MAX_CODE_BITS_1425_SSOT,
    EXPPACK_MODE_CONST_1425_SSOT, EXPPACK_MODE_HUFF_1425_SSOT, EXPPACK_MODE_RAW_1425_SSOT,
    EXPPACK_STREAM_HEADER_BYTES_1425_SSOT,
};

pub const EXPPACK_MAGIC: u32 = EXPPACK_MAGIC_1425_SSOT as u32;
pub const EXPPACK_CHUNK_ELEMS: usize = EXPPACK_CHUNK_ELEMS_1425_SSOT;
pub const EXPPACK_MODE_CONST: u8 = EXPPACK_MODE_CONST_1425_SSOT as u8;
pub const EXPPACK_MODE_HUFF: u8 = EXPPACK_MODE_HUFF_1425_SSOT as u8;
pub const EXPPACK_MODE_RAW: u8 = EXPPACK_MODE_RAW_1425_SSOT as u8;
pub const EXPPACK_MAX_BITS: usize = EXPPACK_MAX_CODE_BITS_1425_SSOT;
pub const EXPPACK_LUT_SIZE: usize = EXPPACK_LUT_SIZE_1425_SSOT;
pub const EXPPACK_STREAM_HDR: usize = EXPPACK_STREAM_HEADER_BYTES_1425_SSOT;
pub const EXPPACK_CHUNK_HDR: usize = EXPPACK_CHUNK_HEADER_BYTES_1425_SSOT;

/// Exact 1-bit left rotation on `u16` (`[s:1 | e:8 | m:7] -> [e:8 | m:7 | s:1]`).
#[inline(always)]
pub const fn rotl16_1(x: u16) -> u16 {
    x.rotate_left(1)
}

/// Exact 1-bit right rotation on `u16` (`[e:8 | m:7 | s:1] -> [s:1 | e:8 | m:7]`).
#[inline(always)]
pub const fn rotr16_1(y: u16) -> u16 {
    y.rotate_right(1)
}

/// Fast deterministic 16-bit integrity checksum (folded FNV-1a over 64-bit lanes) for fail-closed
/// corruption detection on chunk decode.
#[inline]
fn chunk_checksum16(raw_le_bytes: &[u8]) -> u16 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut chunks = raw_le_bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in chunks.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h ^ (h >> 32) ^ (h >> 16)) & 0xFFFF) as u16
}

/// Build length-limited (`<= 10`-bit) canonical Huffman code lengths for up to 256 byte symbols.
/// Returns `None` if fewer than 2 distinct symbols are present (handled by `MODE_CONST`).
fn build_limited_huff_lengths(freqs: &[u32; 256]) -> Option<[u8; 256]> {
    let mut syms: Vec<(u64, u8)> = Vec::with_capacity(64);
    for (s, &f) in freqs.iter().enumerate() {
        if f > 0 {
            syms.push((f as u64, s as u8));
        }
    }
    if syms.len() < 2 {
        return None;
    }

    // Build standard binary Huffman tree using a simple sorted array (<= 256 symbols -> < 2 µs).
    #[derive(Clone)]
    struct Node {
        freq: u64,
        sym: i16, // >= 0 leaf, -1 internal
        left: usize,
        right: usize,
    }
    let mut nodes: Vec<Node> = Vec::with_capacity(syms.len() * 2);
    let mut active: Vec<usize> = Vec::with_capacity(syms.len());
    for &(f, s) in &syms {
        let idx = nodes.len();
        nodes.push(Node {
            freq: f,
            sym: s as i16,
            left: 0,
            right: 0,
        });
        active.push(idx);
    }
    while active.len() > 1 {
        active.sort_unstable_by(|&a, &b| nodes[b].freq.cmp(&nodes[a].freq).then_with(|| b.cmp(&a)));
        let a = active.pop().unwrap();
        let b = active.pop().unwrap();
        let idx = nodes.len();
        nodes.push(Node {
            freq: nodes[a].freq + nodes[b].freq,
            sym: -1,
            left: a,
            right: b,
        });
        active.push(idx);
    }

    let mut lens = [0u8; 256];
    let mut stack = vec![(active[0], 0u8)];
    while let Some((n, depth)) = stack.pop() {
        if nodes[n].sym >= 0 {
            lens[nodes[n].sym as usize] = depth.max(1);
        } else {
            stack.push((nodes[n].left, depth + 1));
            stack.push((nodes[n].right, depth + 1));
        }
    }

    // Clamp code lengths to `EXPPACK_MAX_BITS` (10) while maintaining exact Kraft sum = 2^10 = 1024.
    let max_b = EXPPACK_MAX_BITS as u8;
    let kraft_target: u32 = EXPPACK_LUT_SIZE as u32;
    let mut active_syms: Vec<u8> = syms.iter().map(|&(_, s)| s).collect();
    // Sort by descending frequency so shortening prefers frequent symbols and lengthening prefers rare ones.
    active_syms
        .sort_unstable_by(|&a, &b| freqs[b as usize].cmp(&freqs[a as usize]).then(a.cmp(&b)));

    for &s in &active_syms {
        if lens[s as usize] > max_b {
            lens[s as usize] = max_b;
        }
    }

    let kraft_sum = |l: &[u8; 256]| -> u32 {
        active_syms
            .iter()
            .map(|&s| 1u32 << (max_b - l[s as usize]))
            .sum()
    };

    // If clamping caused Kraft sum > 1024 (oversubscribed), lengthen the rarest symbols with len < max_b.
    while kraft_sum(&lens) > kraft_target {
        let mut changed = false;
        for &s in active_syms.iter().rev() {
            if lens[s as usize] < max_b {
                lens[s as usize] += 1;
                changed = true;
                break;
            }
        }
        if !changed {
            return None;
        }
    }

    // If Kraft sum < 1024 (undersubscribed), shorten the most frequent symbol whose doubling fits.
    while kraft_sum(&lens) < kraft_target {
        let rem = kraft_target - kraft_sum(&lens);
        let mut changed = false;
        for &s in &active_syms {
            let l = lens[s as usize];
            if l > 1 {
                let delta = 1u32 << (max_b - l);
                if delta <= rem {
                    lens[s as usize] = l - 1;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if kraft_sum(&lens) != kraft_target {
        return None;
    }
    Some(lens)
}

/// Assign canonical MSB-first codes `(code, len)` from lengths `1..=10`.
fn assign_canonical_codes(lens: &[u8; 256]) -> Result<[u16; 256], String> {
    let mut bl_count = [0u32; EXPPACK_MAX_BITS + 1];
    let mut kraft = 0u32;
    for &l in lens {
        if l == 0 {
            continue;
        }
        if (l as usize) > EXPPACK_MAX_BITS {
            return Err(format!("exppack: invalid Huffman code length {l}"));
        }
        bl_count[l as usize] += 1;
        kraft += 1u32 << (EXPPACK_MAX_BITS - l as usize);
    }
    if kraft != EXPPACK_LUT_SIZE as u32 {
        return Err(format!(
            "exppack: invalid Huffman Kraft sum {kraft} != {EXPPACK_LUT_SIZE}"
        ));
    }
    let mut next_code = [0u16; EXPPACK_MAX_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=EXPPACK_MAX_BITS {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code as u16;
    }
    let mut codes = [0u16; 256];
    for s in 0..256 {
        let l = lens[s] as usize;
        if l > 0 {
            codes[s] = next_code[l];
            next_code[l] = next_code[l].wrapping_add(1);
        }
    }
    Ok(codes)
}

/// Build the `1,024`-entry direct decode LUT: `lut[idx] = (sym << 4) | len`.
fn build_decode_lut(lens: &[u8; 256], codes: &[u16; 256]) -> [u16; EXPPACK_LUT_SIZE] {
    let mut lut = [0u16; EXPPACK_LUT_SIZE];
    for s in 0..256 {
        let l = lens[s] as usize;
        if l == 0 {
            continue;
        }
        let shift = EXPPACK_MAX_BITS - l;
        let base = (codes[s] as usize) << shift;
        let count = 1usize << shift;
        let entry = ((s as u16) << 4) | (l as u16);
        for slot in &mut lut[base..base + count] {
            *slot = entry;
        }
    }
    lut
}

/// Encode a single chunk of raw little-endian BF16 bytes (`raw.len() == 2 * elems`, `1 <= elems <= 65536`).
fn encode_chunk_raw_le(raw: &[u8]) -> Vec<u8> {
    let elems = raw.len() / 2;
    debug_assert!((1..=EXPPACK_CHUNK_ELEMS).contains(&elems) && raw.len() == elems * 2);

    let mut m_plane = vec![0u8; elems];
    let mut e_plane = vec![0u8; elems];
    let mut freqs = [0u32; 256];

    for i in 0..elems {
        let x = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let y = rotl16_1(x);
        let e = (y >> 8) as u8;
        let m = (y & 0xFF) as u8;
        e_plane[i] = e;
        m_plane[i] = m;
        freqs[e as usize] += 1;
    }

    let first_e = e_plane[0];
    let all_same = freqs[first_e as usize] as usize == elems;

    let mut huff_buf: Vec<u8> = Vec::new();
    let huff_bytes = if all_same {
        elems // ignored when all_same == true
    } else if let Some(lens) = build_limited_huff_lengths(&freqs) {
        if let Ok(codes) = assign_canonical_codes(&lens) {
            let mut active: Vec<(u8, u8)> = Vec::with_capacity(64);
            let mut total_bits: u64 = 0;
            for s in 0..256 {
                if lens[s] > 0 {
                    active.push((s as u8, lens[s]));
                    total_bits += freqs[s] as u64 * lens[s] as u64;
                }
            }
            let byte_len = total_bits.div_ceil(8) as usize;
            let total_huff_len = 2 + active.len() * 2 + 4 + byte_len;
            if total_huff_len < elems {
                huff_buf.reserve(total_huff_len);
                huff_buf.extend_from_slice(&(active.len() as u16).to_le_bytes());
                for &(sym, len) in &active {
                    huff_buf.push(sym);
                    huff_buf.push(len);
                }
                huff_buf.extend_from_slice(&(total_bits as u32).to_le_bytes());
                let bit_start = huff_buf.len();
                huff_buf.resize(bit_start + byte_len, 0u8);
                let mut acc: u64 = 0;
                let mut acc_bits: u32 = 0;
                let mut out_pos = bit_start;
                for &e in &e_plane {
                    let l = lens[e as usize] as u32;
                    let c = codes[e as usize] as u64;
                    acc = (acc << l) | c;
                    acc_bits += l;
                    while acc_bits >= 8 {
                        acc_bits -= 8;
                        huff_buf[out_pos] = (acc >> acc_bits) as u8;
                        out_pos += 1;
                    }
                }
                if acc_bits > 0 {
                    huff_buf[out_pos] = (acc << (8 - acc_bits)) as u8;
                }
                total_huff_len
            } else {
                elems
            }
        } else {
            elems
        }
    } else {
        elems
    };

    let mode = exppack_select_chunk_mode_1425_ir(all_same, huff_bytes as u64, elems as u64) as u8;
    let exp_payload: &[u8] = match mode {
        m if m == EXPPACK_MODE_CONST => core::slice::from_ref(&first_e),
        m if m == EXPPACK_MODE_HUFF => &huff_buf,
        _ => &e_plane,
    };

    let cksum = chunk_checksum16(raw);
    let mut out = Vec::with_capacity(EXPPACK_CHUNK_HDR + elems + exp_payload.len());
    out.push(mode);
    out.push(0u8);
    out.extend_from_slice(&cksum.to_le_bytes());
    out.extend_from_slice(&(elems as u32).to_le_bytes());
    out.extend_from_slice(&(exp_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&m_plane);
    out.extend_from_slice(exp_payload);
    out
}

/// Decode one validated chunk into `dst_raw_le` (`dst_raw_le.len() == 2 * elems`).
fn decode_chunk_into(
    mode: u8,
    cksum: u16,
    elems: usize,
    m_plane: &[u8],
    exp_payload: &[u8],
    dst_raw_le: &mut [u8],
) -> Result<(), String> {
    if m_plane.len() != elems || dst_raw_le.len() != elems * 2 {
        return Err("exppack: chunk output length mismatch".to_string());
    }
    match mode {
        m if m == EXPPACK_MODE_CONST => {
            if exp_payload.len() != 1 {
                return Err("exppack: CONST chunk exp_payload != 1".to_string());
            }
            let e_hi = (exp_payload[0] as u16) << 8;
            for i in 0..elems {
                let y = e_hi | (m_plane[i] as u16);
                let x = rotr16_1(y);
                let b = x.to_le_bytes();
                dst_raw_le[2 * i] = b[0];
                dst_raw_le[2 * i + 1] = b[1];
            }
        }
        m if m == EXPPACK_MODE_RAW => {
            if exp_payload.len() != elems {
                return Err("exppack: RAW chunk exp_payload != elems".to_string());
            }
            for i in 0..elems {
                let y = ((exp_payload[i] as u16) << 8) | (m_plane[i] as u16);
                let x = rotr16_1(y);
                let b = x.to_le_bytes();
                dst_raw_le[2 * i] = b[0];
                dst_raw_le[2 * i + 1] = b[1];
            }
        }
        m if m == EXPPACK_MODE_HUFF => {
            if exp_payload.len() < 6 {
                return Err("exppack: truncated HUFF header".to_string());
            }
            let num_syms = u16::from_le_bytes([exp_payload[0], exp_payload[1]]) as usize;
            if !(2..=256).contains(&num_syms) {
                return Err(format!("exppack: invalid HUFF symbol count {num_syms}"));
            }
            let table_end = 2 + num_syms * 2;
            if exp_payload.len() < table_end + 4 {
                return Err("exppack: truncated HUFF symbol table".to_string());
            }
            let mut lens = [0u8; 256];
            for k in 0..num_syms {
                let sym = exp_payload[2 + k * 2];
                let len = exp_payload[2 + k * 2 + 1];
                if len == 0 || (len as usize) > EXPPACK_MAX_BITS || lens[sym as usize] != 0 {
                    return Err(format!(
                        "exppack: invalid/duplicate HUFF entry sym={sym} len={len}"
                    ));
                }
                lens[sym as usize] = len;
            }
            let bit_len =
                u32::from_le_bytes(exp_payload[table_end..table_end + 4].try_into().unwrap())
                    as usize;
            let bitstream = &exp_payload[table_end + 4..];
            if bit_len.div_ceil(8) > bitstream.len() {
                return Err("exppack: truncated HUFF bitstream".to_string());
            }
            let codes = assign_canonical_codes(&lens)?;
            let lut = build_decode_lut(&lens, &codes);

            let mut acc: u64 = 0;
            let mut avail: usize = 0;
            let mut byte_idx: usize = 0;
            let mut bits_consumed: usize = 0;
            let bs_len = bitstream.len();

            for i in 0..elems {
                while avail < EXPPACK_MAX_BITS && byte_idx < bs_len {
                    acc = (acc << 8) | (bitstream[byte_idx] as u64);
                    avail += 8;
                    byte_idx += 1;
                }
                let peek = if avail >= EXPPACK_MAX_BITS {
                    ((acc >> (avail - EXPPACK_MAX_BITS)) & ((EXPPACK_LUT_SIZE - 1) as u64)) as usize
                } else {
                    ((acc << (EXPPACK_MAX_BITS - avail)) & ((EXPPACK_LUT_SIZE - 1) as u64)) as usize
                };
                let entry = lut[peek];
                let len = (entry & 0xF) as usize;
                if len == 0 || len > avail {
                    return Err("exppack: corrupt HUFF bitstream (underflow)".to_string());
                }
                avail -= len;
                bits_consumed += len;
                let e = entry >> 4;
                let y = (e << 8) | (m_plane[i] as u16);
                let x = rotr16_1(y);
                let b = x.to_le_bytes();
                dst_raw_le[2 * i] = b[0];
                dst_raw_le[2 * i + 1] = b[1];
            }
            if bits_consumed != bit_len {
                return Err(format!(
                    "exppack: HUFF bit_len mismatch consumed={bits_consumed} expected={bit_len}"
                ));
            }
        }
        other => return Err(format!("exppack: unknown chunk mode {other}")),
    }

    let got_cksum = chunk_checksum16(dst_raw_le);
    if got_cksum != cksum {
        return Err(format!(
            "exppack: chunk checksum mismatch got=0x{got_cksum:04x} expected=0x{cksum:04x}"
        ));
    }
    Ok(())
}

/// Compress a raw little-endian BF16 byte buffer (`raw.len() % 2 == 0`) with `100% 0-ULP`
/// lossless `ExpPack` (`rotl16(x, 1)` + 10-bit canonical Huffman exponent coding).
/// Uses `std::thread::scope` parallelism automatically when `num_chunks >= 4`.
pub fn exppack_compress_bf16_bytes(raw_le_bytes: &[u8]) -> Result<Vec<u8>, String> {
    if !raw_le_bytes.len().is_multiple_of(2) {
        return Err(format!(
            "exppack: BF16 byte length {} must be even",
            raw_le_bytes.len()
        ));
    }
    let total_elems = raw_le_bytes.len() / 2;
    let chunk_bytes = EXPPACK_CHUNK_ELEMS * 2;
    let num_chunks = if total_elems == 0 {
        0usize
    } else {
        total_elems.div_ceil(EXPPACK_CHUNK_ELEMS)
    };

    let encoded_chunks: Vec<Vec<u8>> = if num_chunks < 4 {
        raw_le_bytes
            .chunks(chunk_bytes)
            .map(encode_chunk_raw_le)
            .collect()
    } else {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16)
            .min(num_chunks);
        let slices: Vec<&[u8]> = raw_le_bytes.chunks(chunk_bytes).collect();
        let per_worker = num_chunks.div_ceil(n_threads);
        let mut results: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for grp in slices.chunks(per_worker) {
                handles.push(s.spawn(move || {
                    grp.iter()
                        .map(|sl| encode_chunk_raw_le(sl))
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                results.push(h.join().expect("exppack encode worker panicked"));
            }
        });
        results.into_iter().flatten().collect()
    };

    let total_payload: usize = encoded_chunks.iter().map(|c| c.len()).sum();
    let max_allowed = exppack_max_compressed_bytes_1425_ir(total_elems as u64) as usize;
    let mut out = Vec::with_capacity(EXPPACK_STREAM_HDR + total_payload);
    out.extend_from_slice(&EXPPACK_MAGIC.to_le_bytes());
    out.extend_from_slice(&(total_elems as u64).to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    for c in encoded_chunks {
        out.extend_from_slice(&c);
    }
    debug_assert!(
        out.len() <= max_allowed,
        "exppack non-expansion bound violated: {} > {}",
        out.len(),
        max_allowed
    );
    Ok(out)
}

/// Serial single-stream BF16 compression helper used inside [`exppack_compress_bf16_batch`]
/// so parallel multi-block compression (`#1549`) never spawns nested threads.
fn exppack_compress_bf16_bytes_serial(raw_le_bytes: &[u8]) -> Result<Vec<u8>, String> {
    if !raw_le_bytes.len().is_multiple_of(2) {
        return Err(format!(
            "exppack: BF16 byte length {} must be even",
            raw_le_bytes.len()
        ));
    }
    let total_elems = raw_le_bytes.len() / 2;
    let chunk_bytes = EXPPACK_CHUNK_ELEMS * 2;
    let num_chunks = if total_elems == 0 {
        0usize
    } else {
        total_elems.div_ceil(EXPPACK_CHUNK_ELEMS)
    };
    let encoded_chunks: Vec<Vec<u8>> = raw_le_bytes
        .chunks(chunk_bytes)
        .map(encode_chunk_raw_le)
        .collect();
    let total_payload: usize = encoded_chunks.iter().map(|c| c.len()).sum();
    let mut out = Vec::with_capacity(EXPPACK_STREAM_HDR + total_payload);
    out.extend_from_slice(&EXPPACK_MAGIC.to_le_bytes());
    out.extend_from_slice(&(total_elems as u64).to_le_bytes());
    out.extend_from_slice(&(num_chunks as u32).to_le_bytes());
    for c in encoded_chunks {
        out.extend_from_slice(&c);
    }
    Ok(out)
}

/// Issue `#1549`: Compresses a batch of immutable 64-row BF16 host blocks in a single flat
/// `std::thread::scope` pass (no per-block thread spawning), producing standard self-contained
/// `ExpPack` streams (`100% 0-ULP` lossless).
pub fn exppack_compress_bf16_batch(blocks: &[&[u8]]) -> Result<Vec<Vec<u8>>, String> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    if blocks.len() == 1 {
        return Ok(vec![exppack_compress_bf16_bytes(blocks[0])?]);
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 16)
        .min(blocks.len());
    let per_worker = blocks.len().div_ceil(n_threads);
    let mut parts: Vec<Result<Vec<Vec<u8>>, String>> = Vec::with_capacity(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for grp in blocks.chunks(per_worker) {
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(grp.len());
                for &b in grp {
                    local.push(exppack_compress_bf16_bytes_serial(b)?);
                }
                Ok(local)
            }));
        }
        for h in handles {
            parts.push(h.join().expect("exppack batch compress worker panicked"));
        }
    });
    let mut out = Vec::with_capacity(blocks.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// Issue `#1549`: Decompresses a batch of `ExpPack` host blocks in a single flat
/// `std::thread::scope` pass (fail-closed on any corrupted block).
pub fn exppack_decompress_bf16_batch(blocks: &[&[u8]]) -> Result<Vec<Vec<u8>>, String> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    if blocks.len() == 1 {
        return Ok(vec![exppack_decompress_bf16_bytes(blocks[0])?]);
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 16)
        .min(blocks.len());
    let per_worker = blocks.len().div_ceil(n_threads);
    let mut parts: Vec<Result<Vec<Vec<u8>>, String>> = Vec::with_capacity(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for grp in blocks.chunks(per_worker) {
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(grp.len());
                for &b in grp {
                    local.push(exppack_decompress_bf16_bytes(b)?);
                }
                Ok(local)
            }));
        }
        for h in handles {
            parts.push(h.join().expect("exppack batch decompress worker panicked"));
        }
    });
    let mut out = Vec::with_capacity(blocks.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// Fail-closed `0-ULP` decompression of an `ExpPack` stream back into raw little-endian BF16 bytes.
/// Guarantees zero panics and zero OOB access on arbitrary untrusted/corrupted byte slices.
pub fn exppack_decompress_bf16_bytes(encoded: &[u8]) -> Result<Vec<u8>, String> {
    if encoded.len() < EXPPACK_STREAM_HDR {
        return Err("exppack: stream shorter than 16-byte header".to_string());
    }
    let magic = u32::from_le_bytes(encoded[0..4].try_into().unwrap());
    if magic != EXPPACK_MAGIC {
        return Err(format!(
            "exppack: invalid magic 0x{magic:08x} (expected 0x{EXPPACK_MAGIC:08x})"
        ));
    }
    let total_elems = u64::from_le_bytes(encoded[4..12].try_into().unwrap()) as usize;
    let num_chunks = u32::from_le_bytes(encoded[12..16].try_into().unwrap()) as usize;
    if total_elems == 0 {
        if num_chunks != 0 || encoded.len() != EXPPACK_STREAM_HDR {
            return Err("exppack: malformed empty stream".to_string());
        }
        return Ok(Vec::new());
    }
    let expected_chunks = total_elems.div_ceil(EXPPACK_CHUNK_ELEMS);
    if num_chunks != expected_chunks {
        return Err(format!(
            "exppack: num_chunks {num_chunks} != expected {expected_chunks}"
        ));
    }

    struct ChunkSpan<'a> {
        mode: u8,
        cksum: u16,
        elems: usize,
        out_byte_off: usize,
        m_plane: &'a [u8],
        exp_payload: &'a [u8],
    }

    let mut spans: Vec<ChunkSpan<'_>> = Vec::with_capacity(num_chunks);
    let mut off = EXPPACK_STREAM_HDR;
    let mut seen_elems = 0usize;
    for _ in 0..num_chunks {
        if off.saturating_add(EXPPACK_CHUNK_HDR) > encoded.len() {
            return Err("exppack: truncated chunk header".to_string());
        }
        let mode = encoded[off];
        let reserved = encoded[off + 1];
        if reserved != 0 {
            return Err(format!("exppack: non-zero reserved header byte {reserved}"));
        }
        let cksum = u16::from_le_bytes([encoded[off + 2], encoded[off + 3]]);
        let elems = u32::from_le_bytes(encoded[off + 4..off + 8].try_into().unwrap()) as usize;
        let exp_bytes = u32::from_le_bytes(encoded[off + 8..off + 12].try_into().unwrap()) as usize;

        if !exppack_validate_chunk_bounds_1425_ir(
            mode as u64,
            elems as u64,
            exp_bytes as u64,
            off as u64,
            encoded.len() as u64,
        ) {
            return Err(format!(
                "exppack: chunk failed Lean bounds guard (mode={mode}, elems={elems}, exp_bytes={exp_bytes}, off={off}, total={})",
                encoded.len()
            ));
        }
        let m_start = off + EXPPACK_CHUNK_HDR;
        let m_end = m_start + elems;
        let e_end = m_end + exp_bytes;
        spans.push(ChunkSpan {
            mode,
            cksum,
            elems,
            out_byte_off: seen_elems * 2,
            m_plane: &encoded[m_start..m_end],
            exp_payload: &encoded[m_end..e_end],
        });
        seen_elems = seen_elems.saturating_add(elems);
        off = e_end;
    }
    if off != encoded.len() || seen_elems != total_elems {
        return Err(format!(
            "exppack: stream trailing/count mismatch off={off}/{} elems={seen_elems}/{total_elems}",
            encoded.len()
        ));
    }

    let mut out = vec![0u8; total_elems * 2];
    if num_chunks < 4 {
        for sp in &spans {
            decode_chunk_into(
                sp.mode,
                sp.cksum,
                sp.elems,
                sp.m_plane,
                sp.exp_payload,
                &mut out[sp.out_byte_off..sp.out_byte_off + sp.elems * 2],
            )?;
        }
    } else {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16)
            .min(num_chunks);
        let per_worker = num_chunks.div_ceil(n_threads);
        let mut out_rest: &mut [u8] = &mut out;
        let mut work: Vec<(&[ChunkSpan<'_>], &mut [u8])> = Vec::with_capacity(n_threads);
        for grp in spans.chunks(per_worker) {
            let grp_bytes: usize = grp.iter().map(|sp| sp.elems * 2).sum();
            let (dst, rem) = out_rest.split_at_mut(grp_bytes);
            out_rest = rem;
            work.push((grp, dst));
        }
        let mut first_err: Option<String> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(work.len());
            for (grp, dst) in work {
                handles.push(s.spawn(move || -> Result<(), String> {
                    let mut local_off = 0usize;
                    for sp in grp {
                        let len = sp.elems * 2;
                        decode_chunk_into(
                            sp.mode,
                            sp.cksum,
                            sp.elems,
                            sp.m_plane,
                            sp.exp_payload,
                            &mut dst[local_off..local_off + len],
                        )?;
                        local_off += len;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                if let Err(e) = h.join().expect("exppack decode worker panicked") {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        });
        if let Some(e) = first_err {
            return Err(e);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate3_1425_exhaustive_all_65536_u16_patterns_0ulp() {
        // All 65,536 u16 values: ±0.0, subnormals, normals, ±Inf, every NaN payload!
        let mut raw = Vec::with_capacity(65536 * 2);
        for x in 0u16..=u16::MAX {
            assert_eq!(rotr16_1(rotl16_1(x)), x);
            assert_eq!(rotl16_1(rotr16_1(x)), x);
            assert_eq!((rotl16_1(x) >> 8) as u8, ((x >> 7) & 0xFF) as u8);
            raw.extend_from_slice(&x.to_le_bytes());
        }
        let enc = exppack_compress_bf16_bytes(&raw).expect("compress all 65536");
        let dec = exppack_decompress_bf16_bytes(&enc).expect("decompress all 65536");
        assert_eq!(
            dec, raw,
            "exhaustive 65,536 u16 round-trip must be 0-ULP exact"
        );
    }

    #[test]
    fn gate3_1425_realistic_bf16_kv_compression_ratio_and_const_zero_chunk() {
        // 1. All-zero BF16 chunk -> MODE_CONST (~2.0x)
        let zeros = vec![0u8; EXPPACK_CHUNK_ELEMS * 2];
        let enc_z = exppack_compress_bf16_bytes(&zeros).unwrap();
        assert!(
            enc_z.len() <= EXPPACK_STREAM_HDR + EXPPACK_CHUNK_HDR + EXPPACK_CHUNK_ELEMS + 1,
            "zero chunk should hit MODE_CONST"
        );
        assert_eq!(exppack_decompress_bf16_bytes(&enc_z).unwrap(), zeros);

        // 2. Realistic Gaussian BF16 KV distribution (exponents concentrated in 118..=127)
        let n_elems = EXPPACK_CHUNK_ELEMS * 6 + 137; // exercises parallel multi-chunk path + tail
        let mut raw = Vec::with_capacity(n_elems * 2);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..n_elems {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (state >> 32) as u32;
            let sign: u16 = ((r & 1) as u16) << 15;
            // Realistic BF16 KV exponent peak around 124..127 (90%+ mass in 5 exponents)
            let bucket = (r >> 1) % 100;
            let exp: u16 = if bucket < 35 {
                125
            } else if bucket < 65 {
                126
            } else if bucket < 82 {
                124
            } else if bucket < 92 {
                127
            } else if bucket < 97 {
                123
            } else {
                118 + ((r >> 10) % 12) as u16
            };
            let mant: u16 = ((r >> 16) & 0x7F) as u16;
            let bf16 = sign | (exp << 7) | mant;
            raw.extend_from_slice(&bf16.to_le_bytes());
        }
        let enc = exppack_compress_bf16_bytes(&raw).unwrap();
        let ratio = raw.len() as f64 / enc.len() as f64;
        assert!(
            ratio >= 1.45,
            "expected >= 1.45x on realistic BF16 KV distribution, got {ratio:.3}x"
        );
        let dec = exppack_decompress_bf16_bytes(&enc).unwrap();
        assert_eq!(dec, raw, "multi-chunk parallel decode must be 0-ULP exact");
    }

    #[test]
    fn gate5_1425_corrupt_streams_fail_closed_without_panic() {
        let mut raw = Vec::with_capacity(4096 * 2);
        for i in 0u16..4096 {
            let exp = 124 + (i % 5);
            let bf16 = ((i & 1) << 15) | (exp << 7) | (i & 0x7F);
            raw.extend_from_slice(&bf16.to_le_bytes());
        }
        let valid = exppack_compress_bf16_bytes(&raw).unwrap();

        // 1. Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        assert!(exppack_decompress_bf16_bytes(&bad_magic).is_err());

        // 2. Truncated header / payload
        assert!(exppack_decompress_bf16_bytes(&valid[..8]).is_err());
        assert!(exppack_decompress_bf16_bytes(&valid[..valid.len() - 1]).is_err());

        // 3. Invalid mode tag (>= 3)
        let mut bad_mode = valid.clone();
        bad_mode[EXPPACK_STREAM_HDR] = 3;
        assert!(exppack_decompress_bf16_bytes(&bad_mode).is_err());

        // 4. Bitflip inside mantissa or Huffman bitstream -> caught by checksum / bit_len
        let mut bitflip = valid.clone();
        let mid = bitflip.len() / 2;
        bitflip[mid] ^= 0x01;
        assert!(exppack_decompress_bf16_bytes(&bitflip).is_err());

        // 5. Oversized elems (> 65536) in chunk header
        let mut bad_elems = valid.clone();
        bad_elems[EXPPACK_STREAM_HDR + 4..EXPPACK_STREAM_HDR + 8]
            .copy_from_slice(&(65537u32).to_le_bytes());
        assert!(exppack_decompress_bf16_bytes(&bad_elems).is_err());

        // 6. Odd input length rejected on compress
        assert!(exppack_compress_bf16_bytes(&[0u8; 3]).is_err());
    }
}
