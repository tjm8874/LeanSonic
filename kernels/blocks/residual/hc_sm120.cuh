#pragma once
// LeanSonic Verified Model-Block CUDA Header — Hyper-Connection Residual (`hc`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) 4-stream Hyper-Connection combine/inject helpers
// reused by `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::residual::hc {

/// Weighted linear combination across 4 Hyper-Connection residual streams.
__device__ __forceinline__ float hc4_combine(
    float s0, float s1, float s2, float s3,
    float w0, float w1, float w2, float w3) {
    return fmaf(w3, s3, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
}

/// Residual stream injection `dst = alpha * prev + beta * branch`.
__device__ __forceinline__ float hc_inject(float prev, float branch, float alpha, float beta) {
    return fmaf(beta, branch, alpha * prev);
}

} // namespace leansonic::blocks::residual::hc
