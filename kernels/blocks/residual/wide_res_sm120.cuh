#pragma once
// LeanSonic Verified Model-Block CUDA Header — Wide Multi-Stream Residual (`wide_res`, `#1529` Milestone B)

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::residual::wide_res {

/// Fused residual add `out = residual + scale * branch`.
__device__ __forceinline__ float wide_res_add(float residual, float branch, float scale) {
    return fmaf(scale, branch, residual);
}

} // namespace leansonic::blocks::residual::wide_res
