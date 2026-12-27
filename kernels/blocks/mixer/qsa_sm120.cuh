#pragma once
// LeanSonic Verified Model-Block CUDA Header — Query-Sparse Attention (`QSA`, `#1529` Milestone A)
// ==============================================================================================
// Shared Blackwell (`sm_120a`/`sm_121a`) QSA indexer, block-selection, and affine INT8 KV
// device primitives reused by `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`.
// Delegates warp/PDL/rank-key math to `kernels/include/common/`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::blocks::qsa {

/// Warp-wide min/max reduction for Group-32/Group-64 affine INT8 KV quantization.
__device__ __forceinline__ void qsa_warp_minmax(float v, float* out_min, float* out_max) {
    float mn = v;
    float mx = v;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, mask));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    }
    *out_min = mn;
    *out_max = mx;
}

/// Number of complete index blocks of size `block_tokens` (e.g. 4) strictly covering `[0, pos]`.
__device__ __forceinline__ int qsa_num_blocks_for_pos(int pos, int block_tokens) {
    return (pos >= 0 && block_tokens > 0) ? ((pos + 1) / block_tokens) : 0;
}

/// Order-preserving IEEE-754 float -> uint32 radix key for deterministic Top-K block selection.
__device__ __forceinline__ uint32_t qsa_radix_score_key(float score) {
    return leansonic::common::float_to_ord_u32(score);
}

/// Deterministic tie-broken 64-bit `(score, -block_idx)` key (higher score, smaller idx wins).
__device__ __forceinline__ uint64_t qsa_lex_block_key(float score, uint32_t block_idx) {
    return leansonic::common::pack_lex_key(score, block_idx);
}

} // namespace leansonic::blocks::qsa
