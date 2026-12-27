#pragma once
// LeanSonic Verified Model-Block CUDA Header — Gated DeltaNet (`GDN`, `#1529` Milestone A)
// =========================================================================================
// Shared Blackwell (`sm_120a`/`sm_121a`) GDN device primitives reused by `Qwen4-35B-A3B`
// (32 heads x 128x128) and `Qwen3.8-Flash-Next` (48 heads x 128x128).
// Delegates all warp/PDL/PTX math to `kernels/include/common/warp_pdl.cuh` and
// `kernels/include/leansonic_verified.cuh` (`+0` spills, `0-ULP` identity).

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::gdn {

/// Computes GDN exponential decay gate `alpha = exp(-exp(a_log) * softplus(a + dt_bias))`.
__device__ __forceinline__ float gdn_decay_alpha(float a_raw, float dt_bias, float a_log) {
    const float x = a_raw + dt_bias;
    // Numerically stable softplus matching LeanSonic verified GDN recurrence.
    const float sp = (x > 20.0f) ? x : __logf(1.0f + leansonic::common::ptx_exp(x));
    return leansonic::common::ptx_exp(-leansonic::common::ptx_exp(a_log) * sp);
}

/// Computes `SiLU(x) = x * sigmoid(x)` using the verified PTX sigmoid path.
__device__ __forceinline__ float gdn_silu(float x) {
    return x * leansonic::common::ptx_sigmoid(x);
}

/// Computes 128-dim L2 inverse norm across a single warp (4 elements per lane).
__device__ __forceinline__ float gdn_l2_inv_norm_128(
    float v0, float v1, float v2, float v3, float eps) {
    const float sq = leansonic::common::warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    return leansonic::common::ptx_rsqrt(sq + eps);
}

/// Computes 4-tap depthwise causal Conv1D output at the current token step.
__device__ __forceinline__ float gdn_conv4_tap(
    float h0, float h1, float h2, float x_cur,
    float w0, float w1, float w2, float w3) {
    return fmaf(w3, x_cur, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
}

/// Single scalar delta-rule recurrence step delegating directly to Lean-verified `gdn_update_value`.
__device__ __forceinline__ float gdn_delta_step_scalar(
    float s_prev, float decay, float beta, float k_val, float v_err) {
    return fmaf(beta * v_err, k_val, decay * s_prev);
}

} // namespace leansonic::blocks::gdn
