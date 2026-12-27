#pragma once
// LeanSonic Verified Model-Block CUDA Header — Query-Sparse Attention (`QSA`, `#1529` Milestone A)
// ==============================================================================================
// Shared Blackwell (`sm_120a`/`sm_121a`) QSA indexer, block-selection, and affine INT8 KV
// device primitives reused by `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`.
// Delegates warp/PDL/rank-key math to `kernels/include/common/`.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::blocks::qsa {

/// Warp-wide min/max reduction for Group-32/Group-64 affine INT8 KV quantization.
__device__ __forceinline__ void qsa_warp_minmax(float v, float* out_min, float* out_max) {
    float mn = v;
    float mx = v;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, mask));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    }
    *out_min = mn;
    *out_max = mx;
}

/// Number of complete index blocks of size `block_tokens` (e.g. 4) strictly covering `[0, pos]`.
__device__ __forceinline__ int qsa_num_blocks_for_pos(int pos, int block_tokens) {
    return (pos >= 0 && block_tokens > 0) ? ((pos + 1) / block_tokens) : 0;
}

/// Order-preserving IEEE-754 float -> uint32 radix key for deterministic Top-K block selection.
__device__ __forceinline__ uint32_t qsa_radix_score_key(float score) {
    return leansonic::common::float_to_ord_u32(score);
}

/// Deterministic tie-broken 64-bit `(score, -block_idx)` key (higher score, smaller idx wins).
__device__ __forceinline__ uint64_t qsa_lex_block_key(float score, uint32_t block_idx) {
    return leansonic::common::pack_lex_key(score, block_idx);
}

/// Issue `#1555` (Wave 2B): Shared Blackwell `sm_120` QSA Tensor Core packing & MMA helpers.
static_assert(
    leansonic::verified::kBlueprintQsaSmemMax1555 <= leansonic::verified::kBlueprintSm120Smem2Cta1555,
    "QSA block SMEM must respect Blackwell 2-CTA cliff (<= 31,744 B)");

__device__ __forceinline__ uint32_t qsa_pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ uint32_t qsa_pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void qsa_mma_m16n8k16_f16(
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

} // namespace leansonic::blocks::qsa
