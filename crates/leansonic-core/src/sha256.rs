//! SHA-256 for checkpoint, streaming disk eviction (`#861`), and binary provenance.
//!
//! Provides:
//! - [`sha256_hex_scalar_alloc_reference`]: independent allocating scalar oracle (legacy Arm A).
//! - [`Sha256Backend::BorrowedScalar`]: zero-copy borrowed full-block scalar with `<= 128 B`
//!   stack tail padding (Arm B / portable fallback for non-SHA-NI CPUs).
//! - [`Sha256Backend::Auto`]: runtime-detected x86_64 SHA-NI (`sha` + `sse4.1` + `ssse3`)
//!   borrowed-block compression (Arm C), automatically falling back to `BorrowedScalar` when
//!   unsupported. Zero external dependencies (`core::arch::x86_64` stdlib intrinsics only).

/// SHA-256 round constants (FIPS 180-4 §4.2.2).
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 initial hash values (FIPS 180-4 §5.3.3).
const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Maximum stack tail padding buffer size in bytes (`2 * 64 = 128 B`, proven in Lean 4 `#861`).
pub const SHA256_MAX_TAIL_BYTES: usize = crate::generated_spec::SHA256_MAX_TAIL_BYTES_1650_SSOT;

/// Execution backend for SHA-256 compression (`#861`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sha256Backend {
    /// Legacy allocating scalar oracle (`data.to_vec()` + 64-round scalar; Arm A).
    LegacyAllocScalar,
    /// Zero-copy borrowed-slice scalar (`<= 128 B` stack tail; Arm B / non-SHA-NI fallback).
    BorrowedScalar,
    /// Zero-copy borrowed-slice with runtime-detected x86_64 SHA-NI (`sha` + `sse4.1` + `ssse3`),
    /// transparently falling back to `BorrowedScalar` on CPUs without SHA-NI (Arm C / default).
    Auto,
}

/// Returns `true` iff this host CPU supports x86_64 SHA-NI (`sha` + `sse4.1` + `ssse3`) at runtime.
#[inline]
pub fn sha256_shani_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Independent allocating scalar reference oracle (verbatim legacy Arm A implementation).
/// Retained for cross-verification and ABBA benchmarking (`#861`).
pub fn sha256_hex_scalar_alloc_reference(data: &[u8]) -> String {
    let mut h = H0;
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        sha256_compress_block_scalar(&mut h, chunk);
    }
    digest_words_to_hex_string(&h)
}

#[inline]
fn sha256_compress_block_scalar(h: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, wi) in w.iter_mut().take(16).enumerate() {
        *wi = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
        *x = x.wrapping_add(y);
    }
}

#[inline]
fn sha256_compress_blocks_scalar(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        sha256_compress_block_scalar(h, block);
    }
}

/// Builds the 1- or 2-block (`64 B` or `128 B`) FIPS 180-4 padding tail strictly on the stack
/// (`<= SHA256_MAX_TAIL_BYTES = 128 B`) without copying full preceding 64-byte blocks (`#861`).
#[inline]
fn build_padding_tail(rem: &[u8], total_len: usize) -> ([[u8; 64]; 2], usize) {
    debug_assert!(rem.len() < 64);
    let mut tail = [0u8; SHA256_MAX_TAIL_BYTES];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_blocks = if rem.len() < 56 { 1 } else { 2 };
    let bit_len = (total_len as u64).wrapping_mul(8);
    let len_off = tail_blocks * 64 - 8;
    tail[len_off..len_off + 8].copy_from_slice(&bit_len.to_be_bytes());
    let mut blocks = [[0u8; 64]; 2];
    blocks[0].copy_from_slice(&tail[..64]);
    if tail_blocks == 2 {
        blocks[1].copy_from_slice(&tail[64..128]);
    }
    (blocks, tail_blocks)
}

/// Hardware-accelerated x86_64 SHA-NI multi-block compression (`sha` + `sse4.1` + `ssse3`).
///
/// Follows the Intel SHA Extensions algorithm (Sean Gulley et al., Intel SDM Vol. 1/2):
/// keeps `state0 = [F, E, B, A]` and `state1 = [H, G, D, C]` resident in XMM registers across all
/// blocks in `blocks`, using `_mm_sha256rnds2_epu32`, `_mm_sha256msg1_epu32`, and
/// `_mm_sha256msg2_epu32`.
///
/// # Safety
/// Caller MUST verify `sha256_shani_available()` (`sha` + `sse4.1` + `ssse3`) before invoking.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha", enable = "sse4.1", enable = "ssse3")]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn sha256_compress_blocks_shani(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    if blocks.is_empty() {
        return;
    }

    // SAFETY: Caller verified `sha`, `sse4.1`, and `ssse3` via `is_x86_feature_detected!`.
    // All `_mm_loadu_si128` / `_mm_storeu_si128` operate on valid in-bounds slices (`[u8; 64]`
    // and `K: [u32; 64]`) and accept arbitrary byte alignment.
    unsafe {
        let shuf_mask = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);

        // state0 (ABEF): lane3=A, lane2=B, lane1=E, lane0=F
        // state1 (CDGH): lane3=C, lane2=D, lane1=G, lane0=H
        let mut state0 = _mm_set_epi32(h[0] as i32, h[1] as i32, h[4] as i32, h[5] as i32);
        let mut state1 = _mm_set_epi32(h[2] as i32, h[3] as i32, h[6] as i32, h[7] as i32);

        macro_rules! load_k4 {
            ($r:expr) => {
                _mm_loadu_si128(K.as_ptr().add($r) as *const __m128i)
            };
        }

        macro_rules! rounds4 {
            ($m:expr, $r:expr) => {{
                let msg = _mm_add_epi32($m, load_k4!($r));
                state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                let msg_hi = _mm_shuffle_epi32(msg, 0x0E);
                state0 = _mm_sha256rnds2_epu32(state0, state1, msg_hi);
            }};
        }

        macro_rules! schedule_next {
            ($m_dst:expr, $m_prev:expr, $m_prev2:expr) => {{
                let tmp = _mm_alignr_epi8($m_prev, $m_prev2, 4);
                $m_dst = _mm_add_epi32($m_dst, tmp);
                $m_dst = _mm_sha256msg2_epu32($m_dst, $m_prev);
            }};
        }

        for block in blocks {
            let abef_save = state0;
            let cdgh_save = state1;

            let ptr = block.as_ptr();
            let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), shuf_mask);
            let mut msg1 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), shuf_mask);
            let mut msg2 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), shuf_mask);
            let mut msg3 =
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), shuf_mask);

            // Rounds 0..3
            rounds4!(msg0, 0);

            // Rounds 4..7
            rounds4!(msg1, 4);
            msg0 = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 8..11
            rounds4!(msg2, 8);
            msg1 = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 12..15
            rounds4!(msg3, 12);
            schedule_next!(msg0, msg3, msg2);
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 16..19
            rounds4!(msg0, 16);
            schedule_next!(msg1, msg0, msg3);
            msg3 = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 20..23
            rounds4!(msg1, 20);
            schedule_next!(msg2, msg1, msg0);
            msg0 = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 24..27
            rounds4!(msg2, 24);
            schedule_next!(msg3, msg2, msg1);
            msg1 = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 28..31
            rounds4!(msg3, 28);
            schedule_next!(msg0, msg3, msg2);
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 32..35
            rounds4!(msg0, 32);
            schedule_next!(msg1, msg0, msg3);
            msg3 = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 36..39
            rounds4!(msg1, 36);
            schedule_next!(msg2, msg1, msg0);
            msg0 = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 40..43
            rounds4!(msg2, 40);
            schedule_next!(msg3, msg2, msg1);
            msg1 = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 44..47
            rounds4!(msg3, 44);
            schedule_next!(msg0, msg3, msg2);
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 48..51
            rounds4!(msg0, 48);
            schedule_next!(msg1, msg0, msg3);
            msg3 = _mm_sha256msg1_epu32(msg3, msg0);

            // Rounds 52..55
            rounds4!(msg1, 52);
            schedule_next!(msg2, msg1, msg0);

            // Rounds 56..59
            rounds4!(msg2, 56);
            schedule_next!(msg3, msg2, msg1);

            // Rounds 60..63
            rounds4!(msg3, 60);

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        let mut s0 = [0u32; 4];
        let mut s1 = [0u32; 4];
        _mm_storeu_si128(s0.as_mut_ptr() as *mut __m128i, state0);
        _mm_storeu_si128(s1.as_mut_ptr() as *mut __m128i, state1);
        // s0 = [F, E, B, A], s1 = [H, G, D, C]
        h[0] = s0[3];
        h[1] = s0[2];
        h[2] = s1[3];
        h[3] = s1[2];
        h[4] = s0[1];
        h[5] = s0[0];
        h[6] = s1[1];
        h[7] = s1[0];
    }
}

#[inline]
fn sha256_words_borrowed(data: &[u8], use_shani: bool) -> [u32; 8] {
    let mut h = H0;
    let (full_blocks, rem) = data.as_chunks::<64>();
    let (tail_blocks, tail_count) = build_padding_tail(rem, data.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_shani && sha256_shani_available() {
        // SAFETY: `sha256_shani_available()` verified `sha`, `sse4.1`, and `ssse3`.
        unsafe {
            sha256_compress_blocks_shani(&mut h, full_blocks);
            sha256_compress_blocks_shani(&mut h, &tail_blocks[..tail_count]);
        }
        return h;
    }
    let _ = use_shani;
    sha256_compress_blocks_scalar(&mut h, full_blocks);
    sha256_compress_blocks_scalar(&mut h, &tail_blocks[..tail_count]);
    h
}

#[inline]
fn digest_words_to_ascii_hex(h: &[u32; 8]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (wi, &word) in h.iter().enumerate() {
        let base = wi * 8;
        out[base] = HEX[((word >> 28) & 0xF) as usize];
        out[base + 1] = HEX[((word >> 24) & 0xF) as usize];
        out[base + 2] = HEX[((word >> 20) & 0xF) as usize];
        out[base + 3] = HEX[((word >> 16) & 0xF) as usize];
        out[base + 4] = HEX[((word >> 12) & 0xF) as usize];
        out[base + 5] = HEX[((word >> 8) & 0xF) as usize];
        out[base + 6] = HEX[((word >> 4) & 0xF) as usize];
        out[base + 7] = HEX[(word & 0xF) as usize];
    }
    out
}

#[inline]
fn digest_words_to_hex_string(h: &[u32; 8]) -> String {
    let ascii = digest_words_to_ascii_hex(h);
    // SAFETY: `digest_words_to_ascii_hex` writes strictly ASCII hex characters (`0-9a-f`).
    String::from_utf8(ascii.to_vec()).expect("valid ASCII hex")
}

/// Zero-allocation incremental SHA-256 hasher supporting `Auto` (x86_64 SHA-NI) and
/// `BorrowedScalar` backends (`#1163`).
///
/// Produces bit-exact identical digests to [`sha256_ascii_hex_with_backend`] regardless of
/// how input bytes are split across [`Self::update`] calls (e.g., two 16 MiB sub-chunks for
/// a 32 MiB eviction chunk boundary).
#[derive(Debug, Clone)]
pub struct Sha256Incremental {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: usize,
    use_shani: bool,
}

impl Sha256Incremental {
    #[inline]
    pub fn new(backend: Sha256Backend) -> Self {
        let use_shani = matches!(backend, Sha256Backend::Auto) && sha256_shani_available();
        Self {
            h: H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
            use_shani,
        }
    }

    #[inline]
    fn compress_blocks(&mut self, blocks: &[[u8; 64]]) {
        if blocks.is_empty() {
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_shani {
            // SAFETY: `self.use_shani` was set only after `sha256_shani_available()`.
            unsafe {
                sha256_compress_blocks_shani(&mut self.h, blocks);
            }
            return;
        }
        let _ = self.use_shani;
        sha256_compress_blocks_scalar(&mut self.h, blocks);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len());
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.buf_len = 0;
                self.compress_blocks(std::slice::from_ref(&block));
            }
        }
        let (full_blocks, rem) = data.as_chunks::<64>();
        self.compress_blocks(full_blocks);
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    #[inline]
    pub fn finalize_ascii_hex(mut self) -> [u8; 64] {
        let (tail_blocks, tail_count) =
            build_padding_tail(&self.buf[..self.buf_len], self.total_len);
        self.compress_blocks(&tail_blocks[..tail_count]);
        digest_words_to_ascii_hex(&self.h)
    }
}

/// Computes the 64-byte lowercase ASCII hex SHA-256 digest on the stack with zero chunk-sized
/// heap allocation for [`Sha256Backend::BorrowedScalar`] and [`Sha256Backend::Auto`] (`#861`).
pub fn sha256_ascii_hex_with_backend(data: &[u8], backend: Sha256Backend) -> [u8; 64] {
    match backend {
        Sha256Backend::LegacyAllocScalar => {
            let s = sha256_hex_scalar_alloc_reference(data);
            let mut out = [0u8; 64];
            out.copy_from_slice(s.as_bytes());
            out
        }
        Sha256Backend::BorrowedScalar => {
            let h = sha256_words_borrowed(data, false);
            digest_words_to_ascii_hex(&h)
        }
        Sha256Backend::Auto => {
            let h = sha256_words_borrowed(data, true);
            digest_words_to_ascii_hex(&h)
        }
    }
}

/// Computes the lowercase hex SHA-256 digest using the explicitly selected backend (`#861`).
pub fn sha256_hex_with_backend(data: &[u8], backend: Sha256Backend) -> String {
    match backend {
        Sha256Backend::LegacyAllocScalar => sha256_hex_scalar_alloc_reference(data),
        Sha256Backend::BorrowedScalar => {
            let h = sha256_words_borrowed(data, false);
            digest_words_to_hex_string(&h)
        }
        Sha256Backend::Auto => {
            let h = sha256_words_borrowed(data, true);
            digest_words_to_hex_string(&h)
        }
    }
}

/// Computes the lowercase hex SHA-256 digest using borrowed-slice zero-copy compression with
/// runtime-detected x86_64 SHA-NI acceleration and portable scalar fallback (`#861`).
pub fn sha256_hex(data: &[u8]) -> String {
    sha256_hex_with_backend(data, Sha256Backend::Auto)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        let vectors: &[(&[u8], &str)] = &[
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for &(input, expected) in vectors {
            for backend in [
                Sha256Backend::LegacyAllocScalar,
                Sha256Backend::BorrowedScalar,
                Sha256Backend::Auto,
            ] {
                assert_eq!(
                    sha256_hex_with_backend(input, backend),
                    expected,
                    "backend={backend:?} len={}",
                    input.len()
                );
            }
        }
        let long = vec![b'a'; 1000];
        for backend in [
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::BorrowedScalar,
            Sha256Backend::Auto,
        ] {
            assert_eq!(
                sha256_hex_with_backend(&long, backend),
                "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
            );
        }
    }

    #[test]
    fn sha256_all_backends_match_oracle_boundaries_unaligned_and_random_861() {
        // Exact padding boundaries: 0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, etc.
        let lens = [
            0usize, 1, 2, 3, 7, 15, 16, 31, 32, 54, 55, 56, 57, 62, 63, 64, 65, 66, 119, 120, 127,
            128, 129, 191, 192, 193, 255, 256, 1023, 1024, 4097, 65535, 65536, 65537,
        ];
        let max_len = *lens.iter().max().unwrap() + 16;
        let buf: Vec<u8> = (0..max_len).map(|i| ((i * 131 + 17) % 251) as u8).collect();
        for &len in &lens {
            // Test aligned (off=0) and unaligned (off=1, 3, 7, 15) slices
            for off in [0usize, 1, 3, 7, 15] {
                let slice = &buf[off..off + len];
                let ref_hex = sha256_hex_scalar_alloc_reference(slice);
                let b_hex = sha256_hex_with_backend(slice, Sha256Backend::BorrowedScalar);
                let c_hex = sha256_hex_with_backend(slice, Sha256Backend::Auto);
                let c_ascii = sha256_ascii_hex_with_backend(slice, Sha256Backend::Auto);
                assert_eq!(
                    ref_hex, b_hex,
                    "BorrowedScalar mismatch len={len} off={off}"
                );
                assert_eq!(ref_hex, c_hex, "Auto mismatch len={len} off={off}");
                assert_eq!(
                    ref_hex.as_bytes(),
                    &c_ascii[..],
                    "Auto ASCII mismatch len={len} off={off}"
                );
            }
        }
        // Deterministic pseudo-random lengths & splits
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let off = ((seed >> 32) as usize) % 16;
            let len = ((seed >> 16) as usize) % 4096;
            let slice = &buf[off..off + len];
            let ref_hex = sha256_hex_scalar_alloc_reference(slice);
            assert_eq!(
                ref_hex,
                sha256_hex_with_backend(slice, Sha256Backend::BorrowedScalar)
            );
            assert_eq!(ref_hex, sha256_hex_with_backend(slice, Sha256Backend::Auto));
        }
    }

    #[test]
    fn sha256_32mib_boundary_matches_oracle_861() {
        // Test 32 MiB - 1, 32 MiB, and 32 MiB + 1 (exact StreamingDiskEvictor chunk boundary)
        let base = 32 * 1024 * 1024usize;
        let buf: Vec<u8> = (0..base + 2).map(|i| (i % 251) as u8).collect();
        for &(off, len) in &[(0, base - 1), (0, base), (0, base + 1), (1, base)] {
            let slice = &buf[off..off + len];
            let ref_hex = sha256_hex_scalar_alloc_reference(slice);
            let b_hex = sha256_hex_with_backend(slice, Sha256Backend::BorrowedScalar);
            let c_hex = sha256_hex_with_backend(slice, Sha256Backend::Auto);
            assert_eq!(ref_hex, b_hex, "BorrowedScalar mismatch at 32MiB len={len}");
            assert_eq!(ref_hex, c_hex, "Auto mismatch at 32MiB len={len}");
        }
    }

    #[test]
    #[ignore = "CPU microbench for #861 (run with --release -- --ignored --nocapture)"]
    fn bench_sha256_micro_861() {
        use std::time::Instant;
        let len = std::env::var("SHA256_BENCH_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32 * 1024 * 1024);
        let rounds = std::env::var("SHA256_BENCH_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);
        let single_arm = std::env::var("SHA256_BENCH_ONLY").ok();
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let shani = sha256_shani_available();
        println!(
            "[861-MICRO] len={} B ({:.2} MiB) rounds={} sha_ni_available={}",
            len,
            len as f64 / (1024.0 * 1024.0),
            rounds,
            shani
        );
        if let Some(arm) = single_arm {
            let backend = match arm.as_str() {
                "A" => Sha256Backend::LegacyAllocScalar,
                "B" => Sha256Backend::BorrowedScalar,
                _ => Sha256Backend::Auto,
            };
            let t0 = Instant::now();
            let mut last = [0u8; 64];
            for _ in 0..rounds {
                last = sha256_ascii_hex_with_backend(&data, backend);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            println!(
                "[861-MICRO-ONLY arm={arm}] avg={ms:.3} ms digest={}",
                std::str::from_utf8(&last).unwrap()
            );
            return;
        }

        // Warmup & parity check
        let da = sha256_ascii_hex_with_backend(&data, Sha256Backend::LegacyAllocScalar);
        let db = sha256_ascii_hex_with_backend(&data, Sha256Backend::BorrowedScalar);
        let dc = sha256_ascii_hex_with_backend(&data, Sha256Backend::Auto);
        assert_eq!(da, db);
        assert_eq!(da, dc);

        let measure = |backend: Sha256Backend| -> f64 {
            let t0 = Instant::now();
            let d = sha256_ascii_hex_with_backend(&data, backend);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(d, da);
            ms
        };
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|x, y| x.total_cmp(y));
            v[v.len() / 2]
        };

        let run_pair = |name: &str, b0: Sha256Backend, b1: Sha256Backend| {
            let (mut t0s, mut t1s) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for r in 0..rounds {
                let (m0, m1) = if r % 2 == 0 {
                    let x0 = measure(b0);
                    let x1 = measure(b1);
                    let x1b = measure(b1);
                    let x0b = measure(b0);
                    ((x0 + x0b) * 0.5, (x1 + x1b) * 0.5)
                } else {
                    let x1 = measure(b1);
                    let x0 = measure(b0);
                    let x0b = measure(b0);
                    let x1b = measure(b1);
                    ((x0 + x0b) * 0.5, (x1 + x1b) * 0.5)
                };
                if m1 < m0 {
                    wins += 1;
                }
                t0s.push(m0);
                t1s.push(m1);
            }
            let m0 = med(&mut t0s);
            let m1 = med(&mut t1s);
            let gb_s0 = (len as f64 / 1e9) / (m0 / 1e3);
            let gb_s1 = (len as f64 / 1e9) / (m1 / 1e3);
            println!(
                "[861-MICRO {name}] {m0:.3} ms ({gb_s0:.2} GB/s) -> {m1:.3} ms ({gb_s1:.2} GB/s) | {:+.2}% ({:.2}x) | wins={wins}/{rounds}",
                (m1 - m0) / m0 * 100.0,
                m0 / m1
            );
        };

        run_pair(
            "A_vs_B",
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::BorrowedScalar,
        );
        run_pair("B_vs_C", Sha256Backend::BorrowedScalar, Sha256Backend::Auto);
        run_pair(
            "A_vs_C",
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::Auto,
        );
    }

    #[test]
    fn red_green_1163_incremental_sha256_matches_oneshot_across_boundaries() {
        let lens = [0usize, 1, 55, 56, 63, 64, 65, 127, 128, 129, 4097, 65536];
        let backends = [
            Sha256Backend::LegacyAllocScalar,
            Sha256Backend::BorrowedScalar,
            Sha256Backend::Auto,
        ];
        for &len in &lens {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
                .collect();
            let ref_hex = sha256_ascii_hex_with_backend(&data, Sha256Backend::LegacyAllocScalar);
            for &backend in &backends {
                // Split into 2 halves, odd prime steps (17 B), and 32 B steps
                for step in [len.div_ceil(2).max(1), 17usize, 32usize, 64usize] {
                    let mut inc = Sha256Incremental::new(backend);
                    for piece in data.chunks(step) {
                        inc.update(piece);
                    }
                    assert_eq!(
                        inc.finalize_ascii_hex(),
                        ref_hex,
                        "mismatch for len={len} step={step} backend={backend:?}"
                    );
                }
            }
        }
    }
}
