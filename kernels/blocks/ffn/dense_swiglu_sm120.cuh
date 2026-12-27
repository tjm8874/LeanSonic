#pragma once
// LeanSonic Verified Model-Block CUDA Header — Dense FFN (`dense_swiglu` / `relu2`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) Dense MLP activation primitives reused by
// `Muse-Glimmer-1.5` (SwiGLU) and `Dory2.0-4B` (ReLU^2).

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::dense {

/// SwiGLU activation `gate * sigmoid(gate) * up`.
__device__ __forceinline__ float dense_swiglu(float gate, float up) {
    return (gate * leansonic::common::ptx_sigmoid(gate)) * up;
}

/// Squared-ReLU activation `max(0, x)^2` (Dory2.0-4B Nemotron MLP).
__device__ __forceinline__ float dense_relu2(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

} // namespace leansonic::blocks::dense
