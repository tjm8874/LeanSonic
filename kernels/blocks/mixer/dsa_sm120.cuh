#pragma once
// LeanSonic Verified Model-Block CUDA Header — DeepSeek/NemoChonk Sparse MQA (`DSA`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) MQA Top-2048 indexer & score-ordering primitives.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::blocks::dsa {

/// ReLU-weighted indexer head score contribution `w * max(0, dot)`.
__device__ __forceinline__ float dsa_relu_weighted_score(float dot, float weight) {
    return (dot > 0.0f) ? (dot * weight) : 0.0f;
}

/// Order-preserving IEEE-754 float -> uint32 radix sort key for deterministic Top-K selection.
__device__ __forceinline__ uint32_t dsa_radix_key(float score) {
    return leansonic::common::float_to_ord_u32(score);
}

/// Deterministic 64-bit `(score, -idx)` key (higher score, smaller token index wins).
__device__ __forceinline__ uint64_t dsa_lex_key(float score, uint32_t tok_idx) {
    return leansonic::common::pack_lex_key(score, tok_idx);
}

} // namespace leansonic::blocks::dsa
