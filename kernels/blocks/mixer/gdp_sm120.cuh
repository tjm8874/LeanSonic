#pragma once
// LeanSonic Verified Model-Block CUDA Header — Gated DeltaProduct (`GDP r=3`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) GDP rank-3 Householder recurrence primitives
// reused by `Mistral-5-Nano (NemoChonk)` and `Dory2.0-4B`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::gdp {

/// Computes GDP scalar decay `exp(-exp(a_log) * softplus(a + dt_bias))`.
__device__ __forceinline__ float gdp_decay_gate(float a_raw, float dt_bias, float a_log) {
    const float x = a_raw + dt_bias;
    const float sp = (x > 20.0f) ? x : __logf(1.0f + leansonic::common::ptx_exp(x));
    return leansonic::common::ptx_exp(-leansonic::common::ptx_exp(a_log) * sp);
}

/// Computes single rank-1 Householder reflection update `s_new = s_prev - beta * (s_dot_k) * k`.
__device__ __forceinline__ float gdp_householder_step(
    float s_prev, float beta, float s_dot_k, float k_elem) {
    return fmaf(-beta * s_dot_k, k_elem, s_prev);
}

/// 4-tap depthwise causal convolution step for GDP `q`/`k`/`v` channels.
__device__ __forceinline__ float gdp_conv4_tap(
    float h0, float h1, float h2, float x_cur,
    float w0, float w1, float w2, float w3) {
    return fmaf(w3, x_cur, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
}

} // namespace leansonic::blocks::gdp
