#pragma once
// LeanSonic Shared FTZ-Immune IEEE-754 `u32` / `u64` Sortable Rank-Key & Argmax Primitives
// ========================================================================================
// Single Source of Truth (`#1381`, `#1422`, `#1454`, `#1527`):
//   - Order-isomorphic `float <-> uint32_t` bijection (`-0.0f` normalized to `+0.0f` = `0x80000000u`).
//   - Exact `uint64_t` `(score, vocab_id)` lexicographic key where unsigned `>` matches
//     `score_a > score_b || (score_a == score_b && id_a < id_b)` bit-for-bit (`0-ULP`) even on
//     subnormals / `-0.0` / `-Inf` / `NaN` (immune to FTZ hardware comparison quirks!).

#ifndef __CUDACC_RTC__
#include <stdint.h>
#endif
#include "warp_pdl.cuh"

namespace leansonic::common {

// Order-isomorphic IEEE-754 `float -> uint32_t` with `-0.0f` normalized to `+0.0f` (`0x80000000u`).
__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Same order-isomorphic encoding returning `0u` on `NaN` (never beats any valid logit).
__device__ __forceinline__ uint32_t float_to_ord_u32_nan_zero(float f) {
    if (f != f) return 0u;
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Raw IEEE-754 sortable key without `-0.0f` flush (exact parity for radix histogram callers).
__device__ __forceinline__ uint32_t float_to_sortable_u32_raw(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// FTZ-immune total-order `u32` rank key for masked argmax:
//   - `NaN` or `-Inf` (`0xFF800000u`) -> `0u` (rejected / masked out)
//   - `-0.0f` and `+0.0f` -> `0x80000000u` (equal, lowest token ID wins)
//   - Negative finite -> `~bits` (`0x00800000 .. 0x7FFFFFFE`)
//   - Positive finite & `+Inf` -> `bits | 0x80000000u` (`0x80000001 .. 0xFF800000`)
__device__ __forceinline__ uint32_t f32_sortable_rank_u32(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u || bits == 0xFF800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

// Inverse of `float_to_ord_u32`.
__device__ __forceinline__ float ord_u32_to_float(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : (~ord);
    return __uint_as_float(u);
}

// Packs `(score, vocab_id)` into a single `uint64_t` where unsigned `>` implements exact
// lexicographic argmax (`higher score`, tie-broken by `smaller vocab_id`). `NaN` -> `0ULL`.
__device__ __forceinline__ uint64_t pack_lex_key(float score, int32_t id) {
    if (!(score == score)) return 0ULL;
    const uint64_t hi = static_cast<uint64_t>(float_to_ord_u32(score));
    const uint64_t lo = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
    return (hi << 32) | lo;
}

// Packs `(logits_bits, token_id)` directly from raw IEEE-754 `uint32_t` bits (`NaN` / `-Inf` -> `0ULL`).
__device__ __forceinline__ uint64_t pack_masked_rank_key_from_bits_u64(uint32_t bits, uint32_t id) {
    if (bits == 0x80000000u) bits = 0u;
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u || bits == 0xFF800000u) return 0ULL;
    const uint32_t rank = (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
    return (static_cast<uint64_t>(rank) << 32) | static_cast<uint64_t>(~id);
}

// Packs `(score, token_id)` for grammar-masked argmax (`NaN` / `-Inf` rejected to `0ULL`).
__device__ __forceinline__ uint64_t pack_masked_rank_key_u64(float score, uint32_t id) {
    return pack_masked_rank_key_from_bits_u64(__float_as_uint(score), id);
}

__device__ __forceinline__ int32_t unpack_lex_id(uint64_t key) {
    if (key == 0ULL) return 0;
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

// Warp-level `uint64_t` max reduction on lexicographic rank keys (exact `0-ULP` tie-breaking).
__device__ __forceinline__ uint64_t warp_max_lex_key(uint64_t key) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const uint64_t other = shfl_xor_u64(key, mask);
        if (other > key) key = other;
    }
    return key;
}

// Warp-level `(float, int)` exact argmax reduction (lowest index wins ties).
__device__ __forceinline__ void warp_argmax_f32(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

} // namespace leansonic::common
