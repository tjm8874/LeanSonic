//! Bit-exact `BitVec`-verified packing, snapshot header framing, IEEE-754 total-order
//! mapping, and power-of-two bitmask helpers (Issue `#759`).
//!
//! Every function in this module directly mirrors a 100% kernel-checked Lean 4 theorem in
//! `spec/LeanSonic/Proofs/BitExactKernelEquiv.lean` (`0 sorry`, `0 native_decide`, `0` custom
//! axioms, verified by `leanchecker` and `con-ron --verified`).
//!
//! Clean-room formal verification methodology inspired by:
//! - `LARK` (`arXiv:2611.02028`): two-layer reference-spec <-> GPU-kernel equivalence.
//! - `Lean-MLIR` (`opencompl/lean-mlir`, Apache-2.0, `arXiv:2407.03685`): bitvector shift/mask
//!   peephole rewrite soundness.
//! - `FloatLib` (`lean-dojo/FloatLib`, MIT): bit-level low-precision floating-point modeling.

use crate::sticky_slot::Q4KVPK01_HEADER_BYTES;

/// Exact 8-byte ASCII magic for `Q4KVPK01` KV slot snapshots (`q4Kvpk01Magic`).
pub const Q4KVPK01_MAGIC: [u8; 8] = *b"Q4KVPK01";

/// Exact 8-byte ASCII magic for `Q4RECP01` recurrent state snapshots (`q4Recp01Magic`).
pub const Q4RECP01_MAGIC: [u8; 8] = *b"Q4RECP01";

/// Packs two 4-bit NVFP4 nibbles (`lo` in bits `0..3`, `hi` in bits `4..7`) into one byte.
///
/// Mirrors Lean 4 `nvfp4_pack_eq_scalar_ref`, `nvfp4_pack_unpack_roundtrip`,
/// `nvfp4_unpack_pack_roundtrip`, and `nvfp4_pack_fixed_golden`.
#[inline]
pub const fn pack_nvfp4_nibbles(lo: u8, hi: u8) -> u8 {
    ((hi & 0x0F) << 4) | (lo & 0x0F)
}

/// Unpacks one NVFP4 byte into `(lo, hi)` 4-bit nibbles in `0..16`.
///
/// Mirrors Lean 4 `nvfp4_pack_unpack_roundtrip` and `nvfp4_unpack_pack_roundtrip`.
#[inline]
pub const fn unpack_nvfp4_nibbles(byte: u8) -> (u8, u8) {
    (byte & 0x0F, byte >> 4)
}

/// Packs 4 `E8M0` scale bytes into a 32-bit little-endian scale word.
///
/// Mirrors Lean 4 `e8m0_pack_eq_scalar_ref`, `e8m0_pack_unpack_roundtrip`,
/// `e8m0_unpack_pack_roundtrip`, and `e8m0_pack_fixed_golden`.
#[inline]
pub const fn pack_e8m0_word(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    ((b3 as u32) << 24) | ((b2 as u32) << 16) | ((b1 as u32) << 8) | (b0 as u32)
}

/// Unpacks a 32-bit `E8M0` scale word into its 4 lane bytes `(b0, b1, b2, b3)`.
///
/// Mirrors Lean 4 `e8m0_pack_unpack_roundtrip` and `e8m0_unpack_pack_roundtrip`.
#[inline]
pub const fn unpack_e8m0_word(word: u32) -> (u8, u8, u8, u8) {
    (
        (word & 0xFF) as u8,
        ((word >> 8) & 0xFF) as u8,
        ((word >> 16) & 0xFF) as u8,
        ((word >> 24) & 0xFF) as u8,
    )
}

/// 24-byte `Q4KVPK01` slot snapshot header (`magic[8] || pos[8] || kv_mode[4] || qsa_layers[4]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Kvpk01Header {
    pub pos: u64,
    pub kv_mode: u32,
    pub qsa_layers: u32,
}

/// Encodes a `Q4Kvpk01Header` into its exact 24-byte little-endian wire representation.
///
/// Mirrors Lean 4 `q4kvpk01_header_roundtrip_and_golden`, `le32_encode_decode_roundtrip`,
/// and `le64_encode_decode_roundtrip`.
#[inline]
pub const fn encode_q4kvpk01_header(h: Q4Kvpk01Header) -> [u8; Q4KVPK01_HEADER_BYTES] {
    let p = h.pos.to_le_bytes();
    let k = h.kv_mode.to_le_bytes();
    let l = h.qsa_layers.to_le_bytes();
    [
        Q4KVPK01_MAGIC[0],
        Q4KVPK01_MAGIC[1],
        Q4KVPK01_MAGIC[2],
        Q4KVPK01_MAGIC[3],
        Q4KVPK01_MAGIC[4],
        Q4KVPK01_MAGIC[5],
        Q4KVPK01_MAGIC[6],
        Q4KVPK01_MAGIC[7],
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        k[0],
        k[1],
        k[2],
        k[3],
        l[0],
        l[1],
        l[2],
        l[3],
    ]
}

/// Decodes and validates a 24-byte `Q4KVPK01` snapshot header (fail-closed on bad length/magic).
///
/// Mirrors Lean 4 `q4kvpk01_header_roundtrip_and_golden`.
#[inline]
pub fn decode_q4kvpk01_header(bytes: &[u8]) -> Option<Q4Kvpk01Header> {
    if !crate::generated_low_ir::bitexact_header_len_ok_1615_ir(
        bytes.len() as u64,
        Q4KVPK01_HEADER_BYTES as u64,
    ) || bytes[..8] != Q4KVPK01_MAGIC
    {
        return None;
    }
    let pos = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let kv_mode = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
    let qsa_layers = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
    Some(Q4Kvpk01Header {
        pos,
        kv_mode,
        qsa_layers,
    })
}

/// Order-preserving bijection mapping raw IEEE-754 `f32` bits to an unsigned `u32` total order
/// (identical to CUDA `q4_float_to_ord_u32`).
///
/// Mirrors Lean 4 `floatBitsToOrderedU32_bijection` and `floatBitsToOrderedU32_non_nan_order`.
#[inline]
pub const fn float_bits_to_ordered_u32(bits: u32) -> u32 {
    if !crate::generated_low_ir::bitexact_align_pow2_1615_ir(bits as u64, 0x8000_0000) {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Exact inverse of [`float_bits_to_ordered_u32`] across all `2^32` bit patterns.
///
/// Mirrors Lean 4 `floatBitsToOrderedU32_bijection`.
#[inline]
pub const fn ordered_u32_to_float_bits(ord: u32) -> u32 {
    if !crate::generated_low_ir::bitexact_align_pow2_1615_ir(ord as u64, 0x8000_0000) {
        ord ^ 0x8000_0000
    } else {
        !ord
    }
}

/// Canonicalizes IEEE-754 `-0.0` (`0x8000_0000`) to `+0.0` (`0x0000_0000`) so numerical zero
/// ties break strictly by expert/block index (`#751` router compatibility).
///
/// Mirrors Lean 4 `floatBitsToOrderedU32_non_nan_order`.
#[inline]
pub const fn canonicalize_neg_zero_f32_bits(bits: u32) -> u32 {
    if crate::generated_low_ir::audit29_u64_eq_1615_ir(bits as u64, 0x8000_0000) {
        0
    } else {
        bits
    }
}

/// Packs `(ordered_score, expert_idx)` into a descending `u64` tie-break key where strictly
/// larger score wins and equal scores break ties strictly in favor of the **smaller** `expert_idx`.
///
/// Mirrors Lean 4 `router_tiebreak_key_order` and `routerTieKey_toNat`.
#[inline]
pub const fn router_tiebreak_key(ord_score: u32, expert_idx: u8) -> u64 {
    ((ord_score as u64) << 8) | ((!expert_idx) as u64)
}

/// Warp lane (`tid & 31 == tid % 32`) and warp ID (`tid >> 5 == tid / 32`).
///
/// Mirrors Lean 4 `bitvec32_warp_lane_and_id`.
#[inline]
pub const fn warp_lane_and_id(tid: u32) -> (u32, u32) {
    (tid & 31, tid >> 5)
}

/// QSA 4-token block index (`pos >> 2 == pos / 4`) and ring slot (`pos & 3 == pos % 4`).
///
/// Mirrors Lean 4 `bitvec32_qsa_block_and_ring`.
#[inline]
pub const fn qsa_block_and_ring(pos: u32) -> (u32, u32) {
    (pos >> 2, pos & 3)
}

/// 16-byte (`float4` / `uint4`) address alignment test via bitmask.
///
/// Mirrors Lean 4 `bitvec64_align16_mask_iff`.
#[inline]
pub const fn is_aligned_16(addr: u64) -> bool {
    crate::generated_low_ir::bitexact_align_pow2_1615_ir(addr, 15)
}

/// 64-byte alignment test via bitmask (strictly implies 16-byte alignment).
///
/// Mirrors Lean 4 `bitvec64_align64_implies_align16`.
#[inline]
pub const fn is_aligned_64(addr: u64) -> bool {
    crate::generated_low_ir::bitexact_align_pow2_1615_ir(addr, 63)
}

/// Supported 4-bit FP4 tile quantization formats (`#832`, supporting `#805` FlipQuant).
///
/// Mirrors Lean 4 `LeanSonic.Proofs.Fp4FormatEquiv.Fp4Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp4TileFormat {
    /// Standard NVIDIA Blackwell NVFP4 (`E2M1`: `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
    E2M1,
    /// FlipQuant uniform 4-bit FP4 (`E0M3`: `{0, 6/7, 12/7, 18/7, 24/7, 30/7, 36/7, 6}`).
    E0M3,
}

/// Exact `14×` scaled integer decode for `E2M1` (`BitVec 4`, `[-84, +84]`).
///
/// Mirrors Lean 4 `fp4_sign_flip_symmetry`, `fp4_signed_zero_unique`, and
/// `fp4_shared_dynamic_range_x14`.
#[inline]
pub const fn decode_e2m1_x14(nibble: u8) -> i32 {
    let mag: i32 = match nibble & 0x07 {
        0 => 0,
        1 => 7,
        2 => 14,
        3 => 21,
        4 => 28,
        5 => 42,
        6 => 56,
        _ => 84,
    };
    if (nibble & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// Exact `14×` scaled integer decode for uniform `E0M3` (`BitVec 4`, `[-84, +84]`, step `12`).
///
/// Mirrors Lean 4 `fp4_sign_flip_symmetry`, `fp4_e0m3_uniform_step_12`, and
/// `fp4_shared_dynamic_range_x14`.
#[inline]
pub const fn decode_e0m3_x14(nibble: u8) -> i32 {
    let mag: i32 = ((nibble & 0x07) as i32) * 12;
    if (nibble & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// Unified `14×` scaled integer decode for `E2M1` and `E0M3`.
///
/// Mirrors Lean 4 `decodeFp4X14` and `fp4_pack_unpack_preserves_decoded_values`.
#[inline]
pub const fn decode_fp4_x14(fmt: Fp4TileFormat, nibble: u8) -> i32 {
    match fmt {
        Fp4TileFormat::E2M1 => decode_e2m1_x14(nibble),
        Fp4TileFormat::E0M3 => decode_e0m3_x14(nibble),
    }
}

/// Minimum squared quantization error `(x - q)^2` over all 16 codes of `fmt` on the `14×` grid.
///
/// Mirrors Lean 4 `bestCodeErr` and `fp4_bestCodeErr_zero_on_grid`.
#[inline]
pub fn best_fp4_code_and_sq_err_x14(fmt: Fp4TileFormat, x_x14: i32) -> (u8, u64) {
    let mut best_code = 0u8;
    let d0 = (x_x14 as i64) - (decode_fp4_x14(fmt, 0) as i64);
    let mut best_err = (d0 * d0) as u64;
    for code in 1u8..16 {
        let d = (x_x14 as i64) - (decode_fp4_x14(fmt, code) as i64);
        let err = (d * d) as u64;
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    (best_code, best_err)
}

/// Total squared quantization error across an MMA tile `xs_x14` under `fmt`.
///
/// Accumulates in `u128` so arbitrary `&[i32]` slices can never overflow and always match
/// Lean 4 `Nat`-valued `tileErr` (`#865`).
#[inline]
pub fn fp4_tile_err_x14(fmt: Fp4TileFormat, xs_x14: &[i32]) -> u128 {
    xs_x14
        .iter()
        .map(|&x| u128::from(best_fp4_code_and_sq_err_x14(fmt, x).1))
        .sum()
}

/// Tile-level FlipQuant format selector (`E0M3` iff it strictly reduces tile error vs `E2M1`).
///
/// Mirrors Lean 4 `fp4_selectFormat_error_monotone_le_e2m1` and `fp4_selectFormat_globally_optimal`.
#[inline]
pub fn select_fp4_tile_format_x14(xs_x14: &[i32]) -> Fp4TileFormat {
    if fp4_tile_err_x14(Fp4TileFormat::E0M3, xs_x14) < fp4_tile_err_x14(Fp4TileFormat::E2M1, xs_x14)
    {
        Fp4TileFormat::E0M3
    } else {
        Fp4TileFormat::E2M1
    }
}

/// Flat 65,536-entry BPE pair-LUT index `(a << 8) | b`.
///
/// Mirrors Lean 4 `bpe_pair_key_in_bounds`, `bpe_pair_key_injective`, and
/// `bpe_lut_lookup_obs_equiv_linear`.
#[inline]
pub const fn bpe_pair_lut_key(a: u8, b: u8) -> usize {
    ((a as usize) << 8) | (b as usize)
}

/// Streaming UTF-8 incremental decoder cursor modeled as a pure state transition
/// `(state, byte) -> (emitted_chars, next_state)`.
///
/// Mirrors Lean 4 `stream_chunks_obs_equiv_oneshot` and `stream_splitAt_obs_equiv`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamingUtf8Cursor {
    pending: [u8; 4],
    pending_len: usize,
}

impl StreamingUtf8Cursor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed an arbitrary byte chunk and emit all complete UTF-8 scalar values (preserving
    /// partial multi-byte sequences across chunk boundaries with zero state loss).
    pub fn push_bytes(&mut self, chunk: &[u8]) -> String {
        let mut out = String::new();
        for &b in chunk {
            self.push_byte(b, &mut out);
        }
        out
    }

    fn push_byte(&mut self, b: u8, out: &mut String) {
        if self.pending_len == 0 {
            if b < 0x80 {
                out.push(b as char);
                return;
            }
            let expected = utf8_lead_len(b);
            if expected == 0 {
                out.push('\u{FFFD}');
                return;
            }
            self.pending[0] = b;
            self.pending_len = 1;
            return;
        }
        // Continuation byte?
        if (b & 0xC0) == 0x80 {
            self.pending[self.pending_len] = b;
            self.pending_len += 1;
            let expected = utf8_lead_len(self.pending[0]);
            if self.pending_len == expected {
                match core::str::from_utf8(&self.pending[..self.pending_len]) {
                    Ok(s) => out.push_str(s),
                    Err(_) => out.push('\u{FFFD}'),
                }
                self.pending_len = 0;
            }
        } else {
            // Interrupted incomplete sequence -> emit replacement, then reprocess `b`!
            out.push('\u{FFFD}');
            self.pending_len = 0;
            self.push_byte(b, out);
        }
    }

    /// Flush any incomplete trailing sequence at EOF.
    pub fn finish(&mut self) -> String {
        if !crate::generated_low_ir::audit29_u64_eq_1615_ir(self.pending_len as u64, 0) {
            self.pending_len = 0;
            "\u{FFFD}".to_string()
        } else {
            String::new()
        }
    }

    pub fn pending_len(&self) -> usize {
        self.pending_len
    }
}

#[inline]
const fn utf8_lead_len(b: u8) -> usize {
    if crate::generated_low_ir::audit29_u64_lt_1615_ir(b as u64, 0x80) {
        1
    } else if crate::generated_low_ir::audit29_u64_eq_1615_ir((b & 0xE0) as u64, 0xC0) {
        2
    } else if crate::generated_low_ir::audit29_u64_eq_1615_ir((b & 0xF0) as u64, 0xE0) {
        3
    } else if crate::generated_low_ir::audit29_u64_eq_1615_ir((b & 0xF8) as u64, 0xF0) {
        4
    } else {
        0
    }
}

/// Separation guard for yielded-vs-restored streaming cursors (`#801` / `#831`).
///
/// Mirrors Lean 4 `cursor_separation_invariant_preserved`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CursorSeparation {
    prompt_len: usize,
    restored_cursor: usize,
    yielded_cursor: usize,
}

impl CursorSeparation {
    pub fn new(prompt_len: usize) -> Self {
        Self {
            prompt_len,
            restored_cursor: 0,
            yielded_cursor: 0,
        }
    }

    pub fn advance_restored(&mut self, matched: usize) -> Result<(), String> {
        if crate::generated_low_ir::audit29_u64_lt_1615_ir(
            matched as u64,
            self.restored_cursor as u64,
        ) || !crate::generated_low_ir::audit29_u64_le_1615_ir(
            matched as u64,
            self.prompt_len as u64,
        ) {
            return Err(format!(
                "invalid restored cursor {matched} (cur={}, prompt={})",
                self.restored_cursor, self.prompt_len
            ));
        }
        self.restored_cursor = matched;
        Ok(())
    }

    pub fn advance_yielded(&mut self, delta: usize) {
        self.yielded_cursor = self
            .restored_cursor
            .min(self.yielded_cursor.saturating_add(delta));
    }

    pub const fn invariant_holds(&self) -> bool {
        self.yielded_cursor <= self.restored_cursor && self.restored_cursor <= self.prompt_len
    }

    pub const fn restored_cursor(&self) -> usize {
        self.restored_cursor
    }

    pub const fn yielded_cursor(&self) -> usize {
        self.yielded_cursor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_exhaustive_256_scalar_parity_and_golden() {
        for hi in 0u8..16 {
            for lo in 0u8..16 {
                let packed = pack_nvfp4_nibbles(lo, hi);
                let scalar_ref = lo + 16 * hi;
                assert_eq!(packed, scalar_ref);
                assert_eq!(unpack_nvfp4_nibbles(packed), (lo, hi));
            }
        }
        for b in 0u8..=255 {
            let (lo, hi) = unpack_nvfp4_nibbles(b);
            assert_eq!(pack_nvfp4_nibbles(lo, hi), b);
        }
        assert_eq!(pack_nvfp4_nibbles(0xA, 0x5), 0x5A);
        assert_eq!(pack_nvfp4_nibbles(0xF, 0x8), 0x8F);
        assert_eq!(pack_nvfp4_nibbles(0x0, 0x0), 0x00);
    }

    #[test]
    fn e8m0_roundtrip_scalar_ref_and_golden() {
        assert_eq!(pack_e8m0_word(0x7F, 0x80, 0x81, 0x00), 0x0081_807F);
        assert_eq!(unpack_e8m0_word(0x0081_807F), (0x7F, 0x80, 0x81, 0x00));

        let samples: &[(u8, u8, u8, u8)] = &[
            (0x00, 0x00, 0x00, 0x00),
            (0xFF, 0xFF, 0xFF, 0xFF),
            (0x01, 0x02, 0x03, 0x04),
            (0x7F, 0x80, 0x81, 0xFE),
            (0xAA, 0x55, 0xF0, 0x0F),
        ];
        for &(b0, b1, b2, b3) in samples {
            let w = pack_e8m0_word(b0, b1, b2, b3);
            let scalar_ref =
                (b0 as u32) + 256 * ((b1 as u32) + 256 * ((b2 as u32) + 256 * (b3 as u32)));
            assert_eq!(w, scalar_ref);
            assert_eq!(unpack_e8m0_word(w), (b0, b1, b2, b3));
        }
        // Deterministic 4,096-point sweep across all 32 bit positions
        let mut x: u32 = 0x9E37_79B9;
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let (b0, b1, b2, b3) = unpack_e8m0_word(x);
            assert_eq!(pack_e8m0_word(b0, b1, b2, b3), x);
        }
    }

    #[test]
    fn q4kvpk01_header_roundtrip_golden_and_fail_closed() {
        assert_ne!(Q4KVPK01_MAGIC, Q4RECP01_MAGIC);

        let canonical = Q4Kvpk01Header {
            pos: 65536,
            kv_mode: 0,
            qsa_layers: 10,
        };
        let encoded = encode_q4kvpk01_header(canonical);
        let expected_golden: [u8; 24] = [
            0x51, 0x34, 0x4B, 0x56, 0x50, 0x4B, 0x30, 0x31, // "Q4KVPK01"
            0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, // pos = 65536 LE
            0x00, 0x00, 0x00, 0x00, // kv_mode = 0 LE
            0x0A, 0x00, 0x00, 0x00, // qsa_layers = 10 LE
        ];
        assert_eq!(encoded, expected_golden);
        assert_eq!(decode_q4kvpk01_header(&encoded), Some(canonical));

        for &(pos, kv_mode, qsa_layers) in &[
            (0u64, 0u32, 0u32),
            (131_072, 2, 10),
            (1_048_576, 1, 10),
            (u64::MAX, u32::MAX, u32::MAX),
        ] {
            let h = Q4Kvpk01Header {
                pos,
                kv_mode,
                qsa_layers,
            };
            assert_eq!(decode_q4kvpk01_header(&encode_q4kvpk01_header(h)), Some(h));
        }

        // Fail-closed on truncated buffer or Q4RECP01 magic confusion
        assert_eq!(decode_q4kvpk01_header(&encoded[..23]), None);
        let mut wrong_magic = encoded;
        wrong_magic[..8].copy_from_slice(&Q4RECP01_MAGIC);
        assert_eq!(decode_q4kvpk01_header(&wrong_magic), None);
    }

    #[test]
    fn f32_total_order_bijection_subnormals_sentinels_and_router_tiebreak() {
        // Strictly ascending IEEE-754 f32 total-order ladder (covering ±Inf, normals, subnormals, ±0.0, -1 sentinel)
        let ascending_bits: &[u32] = &[
            f32::NEG_INFINITY.to_bits(),
            (-f32::MAX).to_bits(),
            (-1.0f32).to_bits(),
            (-f32::MIN_POSITIVE).to_bits(),
            0x8000_0001, // -smallest subnormal
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            0x0000_0001, // +smallest subnormal
            f32::MIN_POSITIVE.to_bits(),
            1.0f32.to_bits(),
            f32::MAX.to_bits(),
            f32::INFINITY.to_bits(),
        ];

        for &bits in ascending_bits {
            let ord = float_bits_to_ordered_u32(bits);
            assert_eq!(ordered_u32_to_float_bits(ord), bits);
        }
        // Invalid sentinel raw bit pattern `0xFFFF_FFFF` (u32::MAX / -1i32) also bijects cleanly
        assert_eq!(
            ordered_u32_to_float_bits(float_bits_to_ordered_u32(0xFFFF_FFFF)),
            0xFFFF_FFFF
        );

        for pair in ascending_bits.windows(2) {
            let ord_a = float_bits_to_ordered_u32(pair[0]);
            let ord_b = float_bits_to_ordered_u32(pair[1]);
            assert!(
                ord_a < ord_b,
                "order violation: bits {:#010x} (ord={ord_a:#010x}) !< bits {:#010x} (ord={ord_b:#010x})",
                pair[0],
                pair[1]
            );
        }

        // Canonicalization collapses -0.0 to +0.0 so router tie-break favors smaller expert index
        let neg_zero_canon =
            float_bits_to_ordered_u32(canonicalize_neg_zero_f32_bits((-0.0f32).to_bits()));
        let pos_zero_canon =
            float_bits_to_ordered_u32(canonicalize_neg_zero_f32_bits(0.0f32.to_bits()));
        assert_eq!(neg_zero_canon, pos_zero_canon);
        assert!(router_tiebreak_key(neg_zero_canon, 3) > router_tiebreak_key(pos_zero_canon, 7));

        // Strictly larger score always beats smaller expert_idx; equal score favors smaller expert_idx
        let ord_lo = float_bits_to_ordered_u32(1.0f32.to_bits());
        let ord_hi = float_bits_to_ordered_u32(1.000_000_1f32.to_bits());
        assert!(router_tiebreak_key(ord_hi, 255) > router_tiebreak_key(ord_lo, 0));
        for i in 0u8..=254 {
            assert!(router_tiebreak_key(ord_lo, i) > router_tiebreak_key(ord_lo, i + 1));
        }
    }

    #[test]
    fn simd_ptx_bitmask_power_of_two_rewrites_match_arithmetic() {
        for tid in [0u32, 1, 31, 32, 33, 63, 64, 1023, 65535, u32::MAX] {
            let (lane, warp) = warp_lane_and_id(tid);
            assert_eq!(lane, tid % 32);
            assert_eq!(warp, tid / 32);
            let (blk, ring) = qsa_block_and_ring(tid);
            assert_eq!(blk, tid / 4);
            assert_eq!(ring, tid % 4);
        }
        for addr in [0u64, 1, 15, 16, 32, 48, 63, 64, 128, 4096, u64::MAX] {
            assert_eq!(is_aligned_16(addr), addr % 16 == 0);
            if is_aligned_64(addr) {
                assert!(is_aligned_16(addr));
            }
        }
    }

    /// Gate 5 planted-fault mutation kill test: verifies that subtle bit-level regressions
    /// (wrong nibble mask, missing negative-float bit inversion, overlapping shift) are
    /// immediately killed by the bit-exact specification assertions.
    #[test]
    fn planted_bit_level_mutants_are_killed() {
        // Mutant 1: wrong NVFP4 nibble mask `& 0x07` drops bit 3 of `lo = 0x0F`.
        let mutant_nvfp4 = |lo: u8, hi: u8| -> u8 { ((hi & 0x0F) << 4) | (lo & 0x07) };
        assert_ne!(mutant_nvfp4(0x0F, 0x08), pack_nvfp4_nibbles(0x0F, 0x08));

        // Mutant 2: XOR-only `bits ^ 0x8000_0000` reverses negative float ordering (`-2.0 > -1.0`!).
        let mutant_ord = |bits: u32| -> u32 { bits ^ 0x8000_0000 };
        let neg2 = (-2.0f32).to_bits();
        let neg1 = (-1.0f32).to_bits();
        assert!(float_bits_to_ordered_u32(neg2) < float_bits_to_ordered_u32(neg1));
        assert!(
            mutant_ord(neg2) >= mutant_ord(neg1),
            "XOR-only mutant must violate negative f32 monotonicity"
        );

        // Mutant 3: overlapping E8M0 lane-3 shift (`<< 20` instead of `<< 24`) corrupts lane 2.
        let mutant_e8m0 = |b0: u8, b1: u8, b2: u8, b3: u8| -> u32 {
            ((b3 as u32) << 20) | ((b2 as u32) << 16) | ((b1 as u32) << 8) | (b0 as u32)
        };
        assert_ne!(
            mutant_e8m0(0x7F, 0x80, 0x81, 0x01),
            pack_e8m0_word(0x7F, 0x80, 0x81, 0x01)
        );
    }
}
