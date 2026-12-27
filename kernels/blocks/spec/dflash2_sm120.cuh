#pragma once
// LeanSonic Verified Model-Block CUDA Header — DFlash-2 Block-Diffusion Speculative Drafter
// (`#1529` Milestone A)
// =========================================================================================
// Canonical `blocks/spec/dflash2` Blackwell (`sm_120a`/`sm_121a`) entry header.
// Re-exports shared block-diffusion helpers (`leansonic::blocks::dflash2`) and delegates
// all model-gated drafter kernels to `kernels/include/common/dflash2_common.cuh`.

#include "include/common/dflash2_common.cuh"

namespace leansonic::blocks::dflash2 {

/// Resolves the anchor token from either a CUDA-Graph-friendly device pointer (`anchors_opt`)
/// or a scalar eager argument (`anchor_single`).
__device__ __forceinline__ int df2_resolve_anchor(
    int anchor_single, const int32_t* anchors_opt, int slot_i) {
    return (anchors_opt != nullptr) ? anchors_opt[slot_i] : anchor_single;
}

/// Resolves the position/context length from either a device pointer (`ctx_lens_opt`) or scalar.
__device__ __forceinline__ int df2_resolve_ctx_len(
    int ctx_len_single, const int32_t* ctx_lens_opt, int slot_i) {
    return (ctx_lens_opt != nullptr) ? ctx_lens_opt[slot_i] : ctx_len_single;
}

/// Computes SWA ring slot index `pos % ring_cap` for a committed drafter KV token.
__device__ __forceinline__ int df2_ring_slot(int pos, int ring_cap) {
    return (ring_cap > 0) ? (pos % ring_cap) : 0;
}

/// Computes the inclusive SWA lower bound for a query at `q_pos` with window `swa_window`.
__device__ __forceinline__ int df2_swa_window_start(int q_pos, int swa_window) {
    return (q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
}

} // namespace leansonic::blocks::dflash2
