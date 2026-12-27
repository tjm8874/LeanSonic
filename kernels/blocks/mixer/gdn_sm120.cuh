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

/// Issue `#1555` (Wave 2B): Shared Blackwell `sm_120` WY-Chunking triangular matrix helpers
/// (`template <int HALF_C>` so `CHUNK_SIZE = 2 * HALF_C`, e.g., `HALF_C = 32` for Chunk-64 WY).
static_assert(
    leansonic::verified::kBlueprintGdnSmemMax1555 <= leansonic::verified::kBlueprintSm120Smem2Cta1555,
    "GDN block SMEM must respect Blackwell 2-CTA cliff (<= 31,744 B)");

template <int HALF_C = 32>
__device__ __forceinline__ void gdn_wy_store_a_tri(
    float (&a_tri)[HALF_C][2 * HALF_C + 1], int r, int c, float val) {
    if (r > c) {
        if (r >= HALF_C) {
            a_tri[r - HALF_C][c] = val;
        } else {
            a_tri[(HALF_C - 1) - r][(2 * HALF_C - 1) - c] = val;
        }
    }
}

template <int HALF_C = 32>
__device__ __forceinline__ float gdn_wy_load_a_tri(
    const float (&a_tri)[HALF_C][2 * HALF_C + 1], int r, int c) {
    return (r >= HALF_C)
        ? a_tri[r - HALF_C][c]
        : a_tri[(HALF_C - 1) - r][(2 * HALF_C - 1) - c];
}

__device__ __forceinline__ uint32_t gdn_wy_pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float2 gdn_wy_unpack_f16x2(uint32_t u) {
    float lo, hi;
    uint16_t lo_h = static_cast<uint16_t>(u & 0xFFFFu);
    uint16_t hi_h = static_cast<uint16_t>(u >> 16);
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(lo) : "h"(lo_h));
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(hi) : "h"(hi_h));
    return make_float2(lo, hi);
}

__device__ __forceinline__ void gdn_wy_mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

} // namespace leansonic::blocks::gdn
