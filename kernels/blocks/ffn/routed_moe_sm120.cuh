#pragma once
// LeanSonic Verified Model-Block CUDA Header — Routed MoE FFN (`routed_moe`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) MoE router gating & SwiGLU activation primitives.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::blocks::moe {

/// Deterministic `(score, -expert_id)` router key (smaller expert ID wins exact ties).
__device__ __forceinline__ uint64_t moe_router_lex_key(float score, uint32_t expert_id) {
    return leansonic::common::pack_lex_key(score, expert_id);
}

/// SwiGLU activation `SiLU(gate) * up` using verified PTX sigmoid.
__device__ __forceinline__ float moe_swiglu(float gate, float up) {
    return (gate * leansonic::common::ptx_sigmoid(gate)) * up;
}

/// Issue `#1555` (Wave 2B): Shared Blackwell `sm_120` Routed MoE warp-max, vectorized SwiGLU,
/// and deterministic `(score, -expert_id)` Top-K router primitives.
static_assert(
    leansonic::verified::kBlueprintMoeSmemMax1555 <= leansonic::verified::kBlueprintSm120Smem2Cta1555,
    "Routed MoE block SMEM must respect Blackwell 2-CTA cliff (<= 31,744 B)");

__device__ __forceinline__ float moe_warp_max_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float4 moe_swiglu_vec4(float4 g, float4 u) {
    return make_float4(
        moe_swiglu(g.x, u.x),
        moe_swiglu(g.y, u.y),
        moe_swiglu(g.z, u.z),
        moe_swiglu(g.w, u.w));
}

} // namespace leansonic::blocks::moe
