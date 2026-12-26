#pragma once
// LeanSonic Shared RMSNorm, QK-Norm & NeoX RoPE-128 Device Primitives (Issue `#1527`)
// ==================================================================================
// Zero-overhead `__forceinline__` RMSNorm / Gemma-RMSNorm / QK-Norm-RoPE building blocks
// shared across all 6 model suites and DFlash-2 / DMTP block-diffusion drafters.

#ifndef __CUDACC_RTC__
#include <stdint.h>
#endif
#include "warp_pdl.cuh"
#include "rope_dekker.cuh"

namespace leansonic::common {

// Block-wide `inv_rms = rsqrt(sum(x^2) / dim + eps)` across `NW` warps (e.g. `NW=4` or `8`).
template <int NW>
__device__ __forceinline__ float cta_rmsnorm_inv_std(
    float lane_sq, float* __restrict__ smem_red, int warp_id, int lane, float inv_dim, float eps) {
    const float wsq = warp_sum(lane_sq);
    if (lane == 0) smem_red[warp_id] = wsq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < NW; ++i) {
        tot += smem_red[i];
    }
    return ptx_rsqrt(tot * inv_dim + eps);
}

// Exact Newton-Raphson `inv_rms` variant for full-precision target norms.
template <int NW>
__device__ __forceinline__ float cta_rmsnorm_inv_std_nr(
    float lane_sq, float* __restrict__ smem_red, int warp_id, int lane, float inv_dim, float eps) {
    const float wsq = warp_sum(lane_sq);
    if (lane == 0) smem_red[warp_id] = wsq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < NW; ++i) {
        tot += smem_red[i];
    }
    return ptx_rsqrt_nr(tot * inv_dim + eps);
}

// 128-dim per-head RMSNorm + NeoX RoPE (`pos`, `inv_freq64`) using 4 warps (`threadIdx.x in 0..127`).
// Shared bit-for-bit across `Inkling-2`, `Qwen4-DFlash2`, `Inkling2-DFlash2`, and `Qwen3.8-DMTP`.
__device__ __forceinline__ float head_norm_neox_rope128(
    float x,
    const uint32_t* __restrict__ w_bf16_pairs, // [64] (`128` BF16)
    const float* __restrict__ inv_freq64,      // [64]
    int pos,
    float* __restrict__ smem_hd) {             // [128]
    const int d = threadIdx.x;
    const int warp_id = d >> 5;
    const int lane = d & 31;

    const float sq = warp_sum(x * x);
    if (lane == 0) smem_hd[warp_id] = sq;
    __syncthreads();
    const float bsum = smem_hd[0] + smem_hd[1] + smem_hd[2] + smem_hd[3];
    const float inv_rms = ptx_rsqrt(bsum * (1.0f / 128.0f) + 1e-6f);
    __syncthreads();

    const uint32_t wp = w_bf16_pairs[d >> 1];
    const float g = ((d & 1) == 0)
        ? bf16_to_f32(static_cast<uint16_t>(wp & 0xFFFFu))
        : bf16_to_f32(static_cast<uint16_t>(wp >> 16));
    smem_hd[d] = x * inv_rms * g;
    __syncthreads();

    const int i = d & 63;
    float s, c;
    ptx_sincos_rope(pos, inv_freq64[i], &s, &c);
    const float rot = (d < 64)
        ? (smem_hd[d] * c - smem_hd[d + 64] * s)
        : (smem_hd[d - 64] * s + smem_hd[d] * c);
    __syncthreads();
    return rot;
}

// Q8_64 group activation quantizer (`1` warp = `64` cols, `2` cols per lane).
// Shared across `Inkling-2-DFlash2`, `Qwen4-DFlash2`, and `Qwen3.8-DMTP`.
__device__ __forceinline__ void quant_q8_64_group(
    float v0, float v1, int lane, uint32_t* q_row_u32, float* sc_row, int c64) {
    const float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp(amax)) : 0.0f;
    const int q0 = min(127, max(-127, __float2int_rn(v0 * inv)));
    const int q1 = min(127, max(-127, __float2int_rn(v1 * inv)));
    const uint32_t pair16 =
        static_cast<uint32_t>(q0 & 0xFF) | (static_cast<uint32_t>(q1 & 0xFF) << 8);
    const uint32_t pack32 = pair16 | (__shfl_xor_sync(0xFFFFFFFFu, pair16, 1) << 16);
    if ((lane & 1) == 0) q_row_u32[c64 * 16 + (lane >> 1)] = pack32;
    if (lane == 0) sc_row[c64] = amax * (1.0f / 127.0f);
}

} // namespace leansonic::common
