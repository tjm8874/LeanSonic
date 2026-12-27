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

} // namespace leansonic::blocks::moe
