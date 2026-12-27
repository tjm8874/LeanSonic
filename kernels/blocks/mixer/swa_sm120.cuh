#pragma once
// LeanSonic Verified Model-Block CUDA Header — Sliding-Window Attention (`SWA`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) SWA ring-buffer indexing and window-bound helpers
// reused by `Inkling-2-Mini` and `Muse-Glimmer-1.5`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::swa {

/// Inclusive lower bound of the sliding attention window for query position `q_pos`.
__device__ __forceinline__ int swa_window_start(int q_pos, int window_size) {
    return (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
}

/// Ring buffer physical slot index `pos % ring_cap` (branch-free for power-of-two rings).
__device__ __forceinline__ int swa_ring_slot(int pos, int ring_cap) {
    return (ring_cap > 0) ? (pos % ring_cap) : 0;
}

/// Online FlashAttention softmax scalar merge `(m_a, l_a) (+) (m_b, l_b)` returning `(m_new, alpha, beta)`.
__device__ __forceinline__ void swa_online_softmax_factors(
    float m_old, float score, float* m_new, float* alpha, float* beta) {
    const float m = fmaxf(m_old, score);
    *m_new = m;
    *alpha = leansonic::common::ptx_exp(m_old - m);
    *beta  = leansonic::common::ptx_exp(score - m);
}

} // namespace leansonic::blocks::swa
