// ============================================================================
// LeanSonic — Full-GPU `Qwen3.8-Flash-Next` / `Qwen4Exp` SM120 Kernel Suite
// Target: NVIDIA Blackwell (`sm_120a` — RTX PRO 5000 72GB, PRO 4500 32GB, 5070 Ti / 5060 Ti 16GB)
//
// Architecture (`48` layers, `D = 2560`, `hc_count = 4`, `512` experts `Top-10`):
//   - Group-32 4-bit affine (`uint4` `LDG.E.128` = 32 nibbles + BF16 / lossless 24-bit Z24 scale/bias)
//   - Bank-conflict-free `stride = 9` `float4` SMEM staging (`smem_x9[g * 9 + 8].x = sum_x`)
//   - Programmatic Dependent Launch (`pdl_wait` / `pdl_trigger`) across the 48-layer pipeline
//   - 4-Stream Hyper-Connection (`hc_norm4_vec` + fused `hc_down_inj_10k` + fused `hc_up_mix4` + `hc_inject4_vec`)
//   - Layer 1 (`ple_layer_ids = [2]`) 3-Gram Host `Engram`/`PLE` Async HtoD + Dilated-3 Conv4
//   - 36-Layer Gated DeltaNet (`linear_attn`: `16` K-heads, `48` V-heads, `128` dim, FP32 state)
//   - 12-Layer QSA (`self_attn` + `indexer`: `24` Q-heads, `2` KV-heads, `256` dim, Top-512 blocks)
//   - 512-Expert `Top-10` + Gated Shared Expert (`k = 0..10` unified SwiGLU MoE, Z24 `0-ULP` & raw BF16;
//     XOR-swizzled K-sliced `2-CTA/SM` grouped Z24 MoE inspired by TensorFold `ashhart/TensorFold` MIT PR #5602 by `@shantanugoel`)
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
//   - `STACK: 0` (zero local-memory spills)
//   - Zero `CALL.REL.NOINC` (inline PTX `.approx` transcendentals)
//   - Zero 8-bit scalar `LDG.E.[U/S]8` (all byte/16-bit tables read as `uint32_t` / `uint4`)
// ============================================================================

#ifndef __CUDACC_RTC__
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"
#include "include/common/rope_dekker.cuh"
#include "include/common/argmax_rank_key.cuh"

namespace leansonic::qwen38 {

constexpr int kD = leansonic::verified::kQ38Hidden1481;
constexpr int kHcD = leansonic::verified::kQ38HcHidden1481;
constexpr int kExp = leansonic::verified::kQ38NumExperts1481;
constexpr int kTopK = leansonic::verified::kQ38TopK1481;
constexpr int kMoeFf = leansonic::verified::kQ38MoeFf1481;
constexpr int kVocab = leansonic::verified::kQ38Vocab1481;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    float z = x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(z));
    return y;
}

__device__ __forceinline__ float ptx_ln(float x) {
    float lg2;
    asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(lg2) : "f"(x));
    return lg2 * 0.6931471805599453f;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sqrt(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sigmoid(float x) {
    return ptx_rcp(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float ptx_silu(float x) {
    return x * ptx_sigmoid(x);
}

__device__ __forceinline__ float ptx_softplus(float x) {
    return (x > 20.0f) ? x : ptx_ln(1.0f + ptx_exp(x));
}

using leansonic::common::ptx_sincos_rope;
using leansonic::common::ptx_sincos_reduced;
using leansonic::common::warp_sum;

__device__ __forceinline__ float load_bf16_from_u32_array(const uint32_t* __restrict__ p_u32, int idx) {
    uint32_t pair = p_u32[idx >> 1];
    uint16_t u = ((idx & 1) == 0)
        ? static_cast<uint16_t>(pair & 0xFFFFu)
        : static_cast<uint16_t>(pair >> 16);
    return bf16_to_f32(u);
}

// 100% lossless (`0-ULP`) 24-bit planar `(scale, bias)` reconstruction via two `LDG.E.U32` loads.
__device__ __forceinline__ void load_z24_sb_pair(
    const uint32_t* __restrict__ sb_lo_u32,
    const uint32_t* __restrict__ sb_hi_u32,
    size_t idx,
    uint32_t base_sc_m1,
    uint32_t base_bi_m1,
    float* sc_out,
    float* bi_out) {
    uint32_t lo_pair = sb_lo_u32[idx >> 1];
    uint32_t lo16 = (lo_pair >> ((idx & 1u) * 16u)) & 0xFFFFu;
    uint32_t hi_quad = sb_hi_u32[idx >> 2];
    uint32_t hi8 = (hi_quad >> ((idx & 3u) * 8u)) & 0xFFu;

    uint32_t sc_sm = lo16 & 0xFFu;
    uint32_t sc_c = hi8 & 0xFu;
    uint32_t sc_exp = (sc_c == 0u) ? 0u : (base_sc_m1 + sc_c);
    *sc_out = __uint_as_float(((sc_sm & 0x80u) << 24) | (sc_exp << 23) | ((sc_sm & 0x7Fu) << 16));

    uint32_t bi_sm = lo16 >> 8;
    uint32_t bi_c = hi8 >> 4;
    uint32_t bi_exp = (bi_c == 0u) ? 0u : (base_bi_m1 + bi_c);
    *bi_out = __uint_as_float(((bi_sm & 0x80u) << 24) | (bi_exp << 23) | ((bi_sm & 0x7Fu) << 16));
}

// Warp-convergent staging of `n_groups` (`32` floats = `8` `float4`s/group) into bank-conflict-free
// `stride = 9` `float4` SMEM (`36` banks/group), storing `sum_{j=0..31} x_j` in `smem_x9[g * 9 + 8].x`.
__device__ __forceinline__ void stage_x_groups_smem9(
    const float4* x4,
    float4* smem_x9,
    int n_groups,
    int tid,
    int block_threads = 256) {
    const int sub = tid & 7;
    const int groups_per_step = block_threads >> 3;
    const int n_steps = (n_groups + groups_per_step - 1) / groups_per_step;
    for (int step = 0; step < n_steps; ++step) {
        const int g = step * groups_per_step + (tid >> 3);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < n_groups) {
            v = x4[g * 8 + sub];
            smem_x9[g * 9 + sub] = v;
        }
        float s = (v.x + v.y) + (v.z + v.w);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (g < n_groups && sub == 0) {
            smem_x9[g * 9 + 8] = make_float4(s, 0.0f, 0.0f, 0.0f);
        }
    }
}

// 4-chain factored FP32 group-32 dot product over bank-conflict-free `smem_grp9`.
__device__ __forceinline__ float dot_q4_group32_smem9(
    uint4 pk,
    float sc,
    float bi,
    const float4* smem_grp9) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        float4 x0 = smem_grp9[w_idx * 2];
        float4 x1 = smem_grp9[w_idx * 2 + 1];
        a0 = __fmaf_rn(static_cast<float>(w & 0xFu), x0.x, a0);
        a1 = __fmaf_rn(static_cast<float>((w >> 4) & 0xFu), x0.y, a1);
        a2 = __fmaf_rn(static_cast<float>((w >> 8) & 0xFu), x0.z, a2);
        a3 = __fmaf_rn(static_cast<float>((w >> 12) & 0xFu), x0.w, a3);
        a0 = __fmaf_rn(static_cast<float>((w >> 16) & 0xFu), x1.x, a0);
        a1 = __fmaf_rn(static_cast<float>((w >> 20) & 0xFu), x1.y, a1);
        a2 = __fmaf_rn(static_cast<float>((w >> 24) & 0xFu), x1.z, a2);
        a3 = __fmaf_rn(static_cast<float>((w >> 28) & 0xFu), x1.w, a3);
    }
    float dot_nx = (a0 + a1) + (a2 + a3);
    return __fmaf_rn(dot_nx, sc, bi * smem_grp9[8].x);
}

// Bank-conflict-free XOR-swizzled (`i_phys = i ^ (g_local & 7)`) 4-chain factored FP32 group-32 dot product
// (`0 B` SMEM padding, `0-ULP` bit-for-bit identical to `dot_q4_group32_smem9`).
__device__ __forceinline__ float dot_q4_group32_swz8(
    uint4 pk,
    float sc,
    float bi,
    const float4* smem_grp8,
    int swz,
    float grp_sum) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        float4 x0 = smem_grp8[(w_idx * 2) ^ swz];
        float4 x1 = smem_grp8[(w_idx * 2 + 1) ^ swz];
        a0 = __fmaf_rn(static_cast<float>(w & 0xFu), x0.x, a0);
        a1 = __fmaf_rn(static_cast<float>((w >> 4) & 0xFu), x0.y, a1);
        a2 = __fmaf_rn(static_cast<float>((w >> 8) & 0xFu), x0.z, a2);
        a3 = __fmaf_rn(static_cast<float>((w >> 12) & 0xFu), x0.w, a3);
        a0 = __fmaf_rn(static_cast<float>((w >> 16) & 0xFu), x1.x, a0);
        a1 = __fmaf_rn(static_cast<float>((w >> 20) & 0xFu), x1.y, a1);
        a2 = __fmaf_rn(static_cast<float>((w >> 24) & 0xFu), x1.z, a2);
        a3 = __fmaf_rn(static_cast<float>((w >> 28) & 0xFu), x1.w, a3);
    }
    float dot_nx = (a0 + a1) + (a2 + a3);
    return __fmaf_rn(dot_nx, sc, bi * grp_sum);
}

__device__ __forceinline__ float warp_dot_q4_row_smem9(
    const uint4* __restrict__ row_w,
    const uint32_t* __restrict__ row_sc_u32,
    const uint32_t* __restrict__ row_bi_u32,
    const float4* smem_x9,
    int n_groups,
    int lane) {
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint4 pk = row_w[g];
        float sc = load_bf16_from_u32_array(row_sc_u32, g);
        float bi = load_bf16_from_u32_array(row_bi_u32, g);
        acc += dot_q4_group32_smem9(pk, sc, bi, smem_x9 + g * 9);
    }
    return warp_sum(acc);
}

// A BF16 in [128,255] carries its integer offset directly in its fraction.
// Subtract 128 for nonnegative codes and 256 for negative two's-complement codes.
template<unsigned Select>
__device__ __forceinline__ uint32_t q38_scaled_q8_pair(uint32_t word, uint32_t scales) {
    const uint32_t lanes = __byte_perm(word, 0x43434343u, Select);
    const uint32_t biased = lanes & 0xff7fff7fu;
    const uint32_t zero = (lanes & 0x00800080u) | 0x43004300u;
    uint32_t codes, values;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(codes) : "r"(biased), "r"(zero));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(values) : "r"(codes), "r"(scales));
#else
    (void)codes;
    const float c0 = __uint_as_float(biased << 16) - __uint_as_float(zero << 16);
    const float c1 = __uint_as_float(biased & 0xffff0000u) - __uint_as_float(zero & 0xffff0000u);
    const float s0 = __uint_as_float(scales << 16);
    const float s1 = __uint_as_float(scales & 0xffff0000u);
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(values) : "f"(c0 * s0), "f"(c1 * s1));
#endif
    return values;
}

__device__ __forceinline__ float4 q38_scaled_q8_word(uint32_t word, uint16_t scale) {
    const uint32_t scales = static_cast<uint32_t>(scale) * 0x10001u;
    const uint32_t lo = q38_scaled_q8_pair<0x4140>(word, scales);
    const uint32_t hi = q38_scaled_q8_pair<0x4342>(word, scales);
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

// Q4 has a bias plane. Symmetric Q8 stores two signed-code vectors per group
// and rounds each scaled code to BF16 before the FP32 dot.
__device__ __forceinline__ float shared_group_dot(
    const uint4* weights, const uint32_t* scales, const uint32_t* biases,
    size_t group, const float4* x) {
    if (biases) return dot_q4_group32_smem9(weights[group], load_bf16_from_u32_array(scales, group),
                                           load_bf16_from_u32_array(biases, group), x);
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(weights) + 8 * group;
    const uint16_t scale = reinterpret_cast<const uint16_t*>(scales)[group];
    float accum[4] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 w = q38_scaled_q8_word(codes[i], scale);
        const float4 v = x[i];
        accum[0] = __fmaf_rn(w.x, v.x, accum[0]);
        accum[1] = __fmaf_rn(w.y, v.y, accum[1]);
        accum[2] = __fmaf_rn(w.z, v.z, accum[2]);
        accum[3] = __fmaf_rn(w.w, v.w, accum[3]);
    }
    return (accum[0] + accum[1]) + (accum[2] + accum[3]);
}

__device__ __forceinline__ float shared_group_dot_swz8(
    const uint4* weights,
    const uint32_t* scales,
    const uint32_t* biases,
    size_t group,
    const float4* x_swz8,
    int swz,
    float grp_sum) {
    if (biases) {
        return dot_q4_group32_swz8(
            weights[group],
            load_bf16_from_u32_array(scales, group),
            load_bf16_from_u32_array(biases, group),
            x_swz8,
            swz,
            grp_sum);
    }
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(weights) + 8 * group;
    const uint16_t scale = reinterpret_cast<const uint16_t*>(scales)[group];
    float accum[4] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 w = q38_scaled_q8_word(codes[i], scale);
        const float4 v = x_swz8[i ^ swz];
        accum[0] = __fmaf_rn(w.x, v.x, accum[0]);
        accum[1] = __fmaf_rn(w.y, v.y, accum[1]);
        accum[2] = __fmaf_rn(w.z, v.z, accum[2]);
        accum[3] = __fmaf_rn(w.w, v.w, accum[3]);
    }
    return (accum[0] + accum[1]) + (accum[2] + accum[3]);
}

__device__ __forceinline__ float shared_warp_dot(
    const uint4* weights, const uint32_t* scales, const uint32_t* biases,
    size_t row, int groups, const float4* x, int lane) {
    float acc = 0.0f;
    for (int g = lane; g < groups; g += 32)
        acc += shared_group_dot(weights, scales, biases, row * groups + g, x + g * 9);
    return warp_sum(acc);
}

// Standalone entry for numerical and memory tests of the shared-expert inner loop.
extern "C" __global__ void q38_shared_q8_projection(
    const uint4* weights, const uint32_t* scales, const float4* input,
    float* output, int rows, int cols) {
    extern __shared__ float4 staged[];
    const int groups = cols / 32;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    pdl_wait();
    stage_x_groups_smem9(input + static_cast<size_t>(blockIdx.y) * (cols / 4), staged, groups, threadIdx.x);
    __syncthreads();
    if (row < rows) {
        const float sum = shared_warp_dot(weights, scales, nullptr, row, groups, staged, threadIdx.x & 31);
        if ((threadIdx.x & 31) == 0) output[static_cast<size_t>(blockIdx.y) * rows + row] = sum;
    }
    pdl_trigger();
}

__device__ __forceinline__ float warp_dot_q4_row_z24_smem9(
    const uint4* __restrict__ row_w,
    const uint32_t* __restrict__ sb_lo_base,
    const uint32_t* __restrict__ sb_hi_base,
    size_t row_group_base,
    uint32_t base_sc_m1,
    uint32_t base_bi_m1,
    const float4* smem_x9,
    int n_groups,
    int lane) {
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint4 pk = row_w[g];
        float sc, bi;
        load_z24_sb_pair(
            sb_lo_base,
            sb_hi_base,
            row_group_base + static_cast<size_t>(g),
            base_sc_m1,
            base_bi_m1,
            &sc,
            &bi);
        acc += dot_q4_group32_smem9(pk, sc, bi, smem_x9 + g * 9);
    }
    return warp_sum(acc);
}

} // namespace leansonic::qwen38

using namespace leansonic::qwen38;

// ----------------------------------------------------------------------------
// 1. 4-Bit Group-32 Token Embedding Lookup + 4-Stream Hyper-Connection Tile
//    Grid: `(10, 1)`, Block: `256` (`2,560` dims -> tiled into `[4, 2560]`)
// ----------------------------------------------------------------------------
extern "C" __global__ void q38_embed_init_hc4(
    const uint4* __restrict__ w_u128,      // [vocab, 80]
    const uint32_t* __restrict__ sc_u32,   // [vocab, 40] (`80` BF16)
    const uint32_t* __restrict__ bi_u32,   // [vocab, 40] (`80` BF16)
    const int32_t* token_ptr,
    float* out_hc) {                       // [10240]
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    if (d < kD) {
        const int tok = *token_ptr;
        const int g = d >> 5;
        const int sub = d & 31;
        const int w_idx = sub >> 3;
        const int sh = (sub & 7) * 4;

        const uint4 pk = w_u128[static_cast<size_t>(tok) * 80u + g];
        uint32_t word = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        float sc = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(tok) * 40u, g);
        float bi = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(tok) * 40u, g);
        float val = __fmaf_rn(static_cast<float>((word >> sh) & 0xFu), sc, bi);

        out_hc[d] = val;
        out_hc[kD + d] = val;
        out_hc[2 * kD + d] = val;
        out_hc[3 * kD + d] = val;
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 2. SMEM-Staged Group-32 4-Bit Affine GEMV (`cols <= 6144`, `8` rows/CTA)
//    `post_mode`: `0` = linear, `1` = `silu(y * 0.25f)`, `2` = `sigmoid(y)`
// ----------------------------------------------------------------------------
extern "C" __global__ void q38_q4_gemv(
    const uint4* __restrict__ w_u128,      // [rows, cols / 32]
    const uint32_t* __restrict__ sc_u32,   // [rows, cols / 64]
    const uint32_t* __restrict__ bi_u32,   // [rows, cols / 64]
    const float4* x4,                      // [cols / 4]
    float* y,                              // [rows]
    int32_t rows,
    int32_t cols,
    int32_t post_mode) {
    __shared__ float4 smem_x9[192 * 9];    // max `6144 / 32 = 192` groups (`27,648` B SMEM)

    const int tid = threadIdx.x;
    const int n_groups = cols >> 5;
    pdl_wait();
    stage_x_groups_smem9(x4, smem_x9, n_groups, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < rows) {
        const int sc_stride_u32 = cols >> 6;
        float v = warp_dot_q4_row_smem9(
            w_u128 + static_cast<size_t>(row) * n_groups,
            sc_u32 + static_cast<size_t>(row) * sc_stride_u32,
            bi_u32 + static_cast<size_t>(row) * sc_stride_u32,
            smem_x9,
            n_groups,
            lane);
        if (lane == 0) {
            if (post_mode == 1) {
                v = ptx_silu(v * 0.25f);
            } else if (post_mode == 2) {
                v = ptx_sigmoid(v);
            }
            y[row] = v;
        }
    }
    pdl_trigger();
}

// High-occupancy `cols = 2560` (`80` groups -> `11,520` B SMEM = `5` CTAs/SM under 64 KiB carveout!)
extern "C" __global__ void q38_q4_gemv_2560(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const float4* x4,                      // [640]
    float* y,                              // [rows]
    int32_t rows,
    int32_t post_mode) {
    __shared__ float4 smem_x9[80 * 9];     // `11,520` B SMEM -> `5` CTAs/SM (`40` warps/SM)!

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(x4, smem_x9, 80, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < rows) {
        float v = warp_dot_q4_row_smem9(
            w_u128 + static_cast<size_t>(row) * 80u,
            sc_u32 + static_cast<size_t>(row) * 40u,
            bi_u32 + static_cast<size_t>(row) * 40u,
            smem_x9,
            80,
            lane);
        if (lane == 0) {
            if (post_mode == 1) {
                v = ptx_silu(v * 0.25f);
            } else if (post_mode == 2) {
                v = ptx_sigmoid(v);
            }
            y[row] = v;
        }
    }
    pdl_trigger();
}

// Wide `cols = 10240` variant (`46,080` B SMEM) for `hc` `down` (`320` rows) & `inject` (`4` rows)
extern "C" __global__ void q38_q4_gemv_10k(
    const uint4* __restrict__ w_u128,      // [rows, 320]
    const uint32_t* __restrict__ sc_u32,   // [rows, 160]
    const uint32_t* __restrict__ bi_u32,   // [rows, 160]
    const float4* x4,                      // [2560]
    float* y,                              // [rows]
    int32_t rows,
    int32_t post_mode) {
    __shared__ float4 smem_x9[320 * 9];    // `46,080` B SMEM (fits default 48 KiB static limit!)

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(x4, smem_x9, 320, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < rows) {
        float v = warp_dot_q4_row_smem9(
            w_u128 + static_cast<size_t>(row) * 320u,
            sc_u32 + static_cast<size_t>(row) * 160u,
            bi_u32 + static_cast<size_t>(row) * 160u,
            smem_x9,
            320,
            lane);
        if (lane == 0) {
            if (post_mode == 1) {
                v = ptx_silu(v * 0.25f);
            } else if (post_mode == 2) {
                v = ptx_sigmoid(v);
            }
            y[row] = v;
        }
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 3. Layer 1 (`ple_layer_ids = [2]`) Fused PLE Gate + Dilated-3 Conv4 + Inject
//    Grid: `(4, 1)`, Block: `256` (`1` CTA per Hyper-Connection stream `s = 0..3`)
// ----------------------------------------------------------------------------
extern "C" __global__ void q38_ple_inject(
    float* hc_inout,                          // [4, 2560]
    const float* key_raw,                     // [4, 2560] (`key_proj(ple_emb)`)
    const float* val_raw,                     // [2560]    (`value_proj(ple_emb)`)
    const float* __restrict__ norm_key_w,     // [4, 2560] (`f32` effective `1+w` or `w`)
    const float* __restrict__ norm_query_w,   // [4, 2560]
    const float* __restrict__ norm_conv_w,    // [4, 2560]
    const float4* __restrict__ conv_w4,       // [4, 2560] (`[w0, w1, w2, w3]`)
    float* ple_hist9,                         // [9, 10240] ring buffer
    const int32_t* pos_ptr) {
    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float smem_c[8];
    __shared__ float smem_scalars[4]; // [inv_k, inv_q, sig_gate, inv_gv]

    const int s = blockIdx.x; // 0..3
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* nk_s = norm_key_w + s * kD;
    const float* nq_s = norm_query_w + s * kD;
    const float* nc_s = norm_conv_w + s * kD;
    const float4* cw_s = conv_w4 + s * kD;

    pdl_wait();
    const int pos = *pos_ptr;
    float* hc_s = hc_inout + s * kD;
    const float* kr_s = key_raw + s * kD;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    float sq_v = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        float kv = kr_s[d];
        float qv = hc_s[d];
        float vv = val_raw[d];
        sq_k += kv * kv;
        sq_q += qv * qv;
        sq_v += vv * vv;
    }
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    sq_v = warp_sum(sq_v);
    if (lane == 0) {
        smem_a[warp_id] = sq_k;
        smem_b[warp_id] = sq_q;
        smem_c[warp_id] = sq_v;
    }
    __syncthreads();
    if (warp_id == 0) {
        float tk = (lane < 8) ? smem_a[lane] : 0.0f;
        float tq = (lane < 8) ? smem_b[lane] : 0.0f;
        float tv = (lane < 8) ? smem_c[lane] : 0.0f;
        tk = warp_sum(tk);
        tq = warp_sum(tq);
        tv = warp_sum(tv);
        if (lane == 0) {
            smem_scalars[0] = ptx_rsqrt(tk * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[1] = ptx_rsqrt(tq * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[3] = tv * (1.0f / 2560.0f);
        }
    }
    __syncthreads();

    const float inv_k = smem_scalars[0];
    const float inv_q = smem_scalars[1];
    float dot = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        float kn = kr_s[d] * inv_k * nk_s[d];
        float qn = hc_s[d] * inv_q * nq_s[d];
        dot += kn * qn;
    }
    dot = warp_sum(dot);
    if (lane == 0) smem_a[warp_id] = dot;
    __syncthreads();
    if (warp_id == 0) {
        float td = (lane < 8) ? smem_a[lane] : 0.0f;
        td = warp_sum(td);
        if (lane == 0) {
            float g = td * 0.01976423537605237f;
            float g_abs = fabsf(g);
            float g_clamp = (g_abs < 1e-6f) ? 1e-6f : g_abs;
            float signed_sqrt = (g > 0.0f) ? ptx_sqrt(g_clamp) : ((g < 0.0f) ? -ptx_sqrt(g_clamp) : 0.0f);
            float sig = ptx_sigmoid(signed_sqrt);
            smem_scalars[2] = sig;
            smem_scalars[3] = ptx_rsqrt(sig * sig * smem_scalars[3] + 1e-6f);
        }
    }
    __syncthreads();

    const float sig_g = smem_scalars[2];
    const float inv_gv = smem_scalars[3];
    const int s_m9 = pos % 9;
    const int s_m6 = (pos + 3) % 9;
    const int s_m3 = (pos + 6) % 9;

    for (int d = tid; d < kD; d += 256) {
        const int ch = s * kD + d;
        float gv = sig_g * val_raw[d];
        float gvn = gv * inv_gv * nc_s[d];

        float x_m9 = ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch];
        float x_m6 = ple_hist9[static_cast<size_t>(s_m6) * kHcD + ch];
        float x_m3 = ple_hist9[static_cast<size_t>(s_m3) * kHcD + ch];
        ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch] = gvn;

        float4 cw = cw_s[d];
        float c_out = ptx_silu(cw.x * x_m9 + cw.y * x_m6 + cw.z * x_m3 + cw.w * gvn);
        hc_s[d] += gv + c_out;
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 4. 4-Stream Hyper-Connection Norm, Fused Down+Inject, Fused Up+Mix, and Inject
// ----------------------------------------------------------------------------
// Original ABI preserved (`Grid (4, 1)`, `Block 256`), upgraded with register-cached `float4`!
// Residual folding inspired by Basalt (jesdga95/basalt, MIT).
__device__ __forceinline__ float4 q38_hc_add_branch(float4 h, float4 b, float w) {
    return make_float4(h.x + b.x * w, h.y + b.y * w, h.z + b.z * w, h.w + b.w * w);
}

template <bool Inject>
__device__ __forceinline__ void q38_hc_norm_rows(const float* hc_in, const float* hc_gamma,
    float* hc_normed, float* hc_out, const float4* branch, const float* inj) {
    __shared__ float smem_sq[8];
    __shared__ float smem_inv;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float4* gam4 = reinterpret_cast<const float4*>(hc_gamma + s * kD);

    pdl_wait();
    const float4* src4 = reinterpret_cast<const float4*>(hc_in + s * kD);
    float4* dst4 = reinterpret_cast<float4*>(hc_normed + s * kD);

    float4 r0 = src4[tid];
    float4 r1 = src4[tid + 256];
    float4 r2 = (tid < 128) ? src4[tid + 512] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if constexpr (Inject) {
        const float weight = 2.0f * ptx_sigmoid(inj[s] * 0.25f);
        float4* updated = reinterpret_cast<float4*>(hc_out + s * kD);
        r0 = q38_hc_add_branch(r0, branch[tid], weight);
        r1 = q38_hc_add_branch(r1, branch[tid + 256], weight);
        updated[tid] = r0;
        updated[tid + 256] = r1;
        if (tid < 128) {
            r2 = q38_hc_add_branch(r2, branch[tid + 512], weight);
            updated[tid + 512] = r2;
        }
    }
    float sq = (r0.x * r0.x + r0.y * r0.y) + (r0.z * r0.z + r0.w * r0.w)
             + (r1.x * r1.x + r1.y * r1.y) + (r1.z * r1.z + r1.w * r1.w)
             + (r2.x * r2.x + r2.y * r2.y) + (r2.z * r2.z + r2.w * r2.w);
    sq = warp_sum(sq);
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_sq[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem_inv = ptx_rsqrt(tot * (1.0f / 2560.0f) + 1e-6f);
    }
    __syncthreads();

    const float inv = smem_inv;
    {
        float4 g0 = gam4[tid];
        dst4[tid] = make_float4(r0.x * inv * g0.x, r0.y * inv * g0.y, r0.z * inv * g0.z, r0.w * inv * g0.w);
        float4 g1 = gam4[tid + 256];
        dst4[tid + 256] = make_float4(r1.x * inv * g1.x, r1.y * inv * g1.y, r1.z * inv * g1.z, r1.w * inv * g1.w);
        if (tid < 128) {
            float4 g2 = gam4[tid + 512];
            dst4[tid + 512] = make_float4(r2.x * inv * g2.x, r2.y * inv * g2.y, r2.z * inv * g2.z, r2.w * inv * g2.w);
        }
    }
    pdl_trigger();
}

extern "C" __global__ void q38_hc_norm4(const float* hc_in, const float* hc_gamma,
                                         float* hc_normed) {
    q38_hc_norm_rows<false>(hc_in, hc_gamma, hc_normed, nullptr, nullptr, nullptr);
}

extern "C" __global__ void q38_hc_inject_and_norm4(float* hc_inout, const float4* branch,
    const float* inj, const float* hc_gamma, float* hc_normed) {
    q38_hc_norm_rows<true>(hc_inout, hc_gamma, hc_normed, hc_inout, branch, inj);
}

// Fused `hc.down [320, 10240]` (`silu(y*0.25)`) + optional `hc.inject [4, 10240]` (linear)
// Grid: `(81, 1)` when `has_inject == 1` (`80` when `0`), Block: `256` (`2` warps/row = `4` rows/CTA -> `81` SMs active!)
extern "C" __global__ void q38_hc_down_inj_10k(
    const uint4* __restrict__ down_w,     // [320, 320]
    const uint32_t* __restrict__ down_sc, // [320, 160]
    const uint32_t* __restrict__ down_bi, // [320, 160]
    const uint4* __restrict__ inj_w,      // [4, 320] (nullable when `has_inject == 0`)
    const uint32_t* __restrict__ inj_sc,  // [4, 160]
    const uint32_t* __restrict__ inj_bi,  // [4, 160]
    const float4* hc_normed4,             // [2560] (`10,240` floats)
    float* hc_low_out,                    // [320]
    float* hc_inj4_out,                   // [4]
    int32_t has_inject) {
    __shared__ float4 smem_x9[320 * 9];   // `46,080` B SMEM
    __shared__ float smem_pair[8];

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(hc_normed4, smem_x9, 320, tid);
    __syncthreads();

    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int row_local = warp_id >> 1;    // 0..3 (`2` warps collaborate on each row!)
    const int half_id = warp_id & 1;       // 0 or 1
    const int row = blockIdx.x * 4 + row_local;
    const int max_rows = has_inject ? 324 : 320;

    float part = 0.0f;
    if (row < max_rows) {
        const uint4* rw = (row < 320)
            ? (down_w + static_cast<size_t>(row) * 320u)
            : (inj_w + static_cast<size_t>(row - 320) * 320u);
        const uint32_t* rsc = (row < 320)
            ? (down_sc + static_cast<size_t>(row) * 160u)
            : (inj_sc + static_cast<size_t>(row - 320) * 160u);
        const uint32_t* rbi = (row < 320)
            ? (down_bi + static_cast<size_t>(row) * 160u)
            : (inj_bi + static_cast<size_t>(row - 320) * 160u);

        for (int g = half_id * 32 + lane; g < 320; g += 64) {
            uint4 pk = rw[g];
            float sc = load_bf16_from_u32_array(rsc, g);
            float bi = load_bf16_from_u32_array(rbi, g);
            part += dot_q4_group32_smem9(pk, sc, bi, smem_x9 + g * 9);
        }
        part = warp_sum(part);
        if (lane == 0) {
            smem_pair[warp_id] = part;
        }
    }
    __syncthreads();

    if (row < max_rows && half_id == 0 && lane == 0) {
        float v = smem_pair[warp_id] + smem_pair[warp_id + 1];
        if (row < 320) {
            hc_low_out[row] = ptx_silu(v * 0.25f);
        } else {
            hc_inj4_out[row - 320] = v;
        }
    }
    pdl_trigger();
}

// Fused `hc.up [10240, 320]` (`sigmoid`) + `hc_mix4` (`0.25 * sum_{s=0..3} sig(up[s,d]) * hc_normed[s,d]`)
// Grid: `(320, 1)`, Block: `256` (`1` warp computes ALL `4` streams `s = 0..3` of output `d`! `1.4 KiB` SMEM -> `6` CTAs/SM!)
extern "C" __global__ void q38_hc_up_mix4(
    const uint4* __restrict__ up_w,       // [10240, 10]
    const uint32_t* __restrict__ up_sc,   // [10240, 5]
    const uint32_t* __restrict__ up_bi,   // [10240, 5]
    const float4* hc_low4,                // [80] (`320` floats = `10` groups)
    const float* hc_normed,               // [4, 2560]
    float* mixed_out) {                   // [2560]
    __shared__ float4 smem_low9[10 * 9];  // `1,440` B SMEM -> `6` CTAs/SM (`48` warps/SM = `100%` occupancy!)

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(hc_low4, smem_low9, 10, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp_id;
    if (d < kD) {
        const int s = lane >> 3;          // 0..3 (`8` lanes per stream `s`!)
        const int sub_lane = lane & 7;    // 0..7
        const size_t row = static_cast<size_t>(s) * kD + static_cast<size_t>(d);
        const uint4* rw = up_w + row * 10u;
        const uint32_t* rsc = up_sc + row * 5u;
        const uint32_t* rbi = up_bi + row * 5u;

        // Iteration 0: `g = sub_lane` (`0..7`), Iteration 1: `g = 8 + sub_lane` (`8..9` for `sub_lane < 2`)
        float acc = 0.0f;
        {
            const int g0 = sub_lane;
            uint4 pk0 = rw[g0];
            float sc0 = load_bf16_from_u32_array(rsc, g0);
            float bi0 = load_bf16_from_u32_array(rbi, g0);
            acc += dot_q4_group32_smem9(pk0, sc0, bi0, smem_low9 + g0 * 9);
        }
        if (sub_lane < 2) {
            const int g1 = 8 + sub_lane;
            uint4 pk1 = rw[g1];
            float sc1 = load_bf16_from_u32_array(rsc, g1);
            float bi1 = load_bf16_from_u32_array(rbi, g1);
            acc += dot_q4_group32_smem9(pk1, sc1, bi1, smem_low9 + g1 * 9);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

        float weighted = 0.0f;
        if (sub_lane == 0) {
            weighted = ptx_sigmoid(acc) * hc_normed[row];
        }
        weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 16);
        weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 8);
        if (lane == 0) {
            mixed_out[d] = weighted * 0.25f;
        }
    }
    pdl_trigger();
}

// Original ABI preserved (`Grid (10, 1)`, `Block 256`)
extern "C" __global__ void q38_hc_mix4(
    const float* hc_normed,               // [4, 2560]
    const float* hc_up_sig,               // [4, 2560] (`sigmoid(up)`)
    float* mixed_out) {                   // [2560]
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    if (d < kD) {
        float sum = hc_up_sig[d] * hc_normed[d]
                  + hc_up_sig[kD + d] * hc_normed[kD + d]
                  + hc_up_sig[2 * kD + d] * hc_normed[2 * kD + d]
                  + hc_up_sig[3 * kD + d] * hc_normed[3 * kD + d];
        mixed_out[d] = sum * 0.25f;
    }
    pdl_trigger();
}

// Original ABI preserved (`Grid (40, 1)`, `Block 256`)
extern "C" __global__ void q38_hc_inject4(
    float* hc_inout,                      // [4, 2560]
    const float* branch_out,              // [2560]
    const float* inj_raw4) {              // [4]
    const int idx = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    if (idx < kHcD) {
        const int s = idx / kD;
        const int d = idx - s * kD;
        const float w = 2.0f * ptx_sigmoid(inj_raw4[s] * 0.25f);
        hc_inout[idx] += branch_out[d] * w;
    }
    pdl_trigger();
}

// `float4`-vectorized `hc_inject4` (`Grid (3, 1)`, `Block 256` -> `640` `float4`s across `4` streams in 1 pass!)
extern "C" __global__ void q38_hc_inject4_vec(
    float4* hc_inout4,                    // [4, 640]
    const float4* branch_out4,            // [640]
    const float4* inj_raw4) {             // [1] (`4` floats)
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    pdl_wait();
    if (d4 < 640) {
        const float4 raw = *inj_raw4;
        const float w0 = 2.0f * ptx_sigmoid(raw.x * 0.25f);
        const float w1 = 2.0f * ptx_sigmoid(raw.y * 0.25f);
        const float w2 = 2.0f * ptx_sigmoid(raw.z * 0.25f);
        const float w3 = 2.0f * ptx_sigmoid(raw.w * 0.25f);
        const float4 b = branch_out4[d4];

        float4 h0 = hc_inout4[d4];
        hc_inout4[d4] = make_float4(h0.x + b.x * w0, h0.y + b.y * w0, h0.z + b.z * w0, h0.w + b.w * w0);
        float4 h1 = hc_inout4[640 + d4];
        hc_inout4[640 + d4] = make_float4(h1.x + b.x * w1, h1.y + b.y * w1, h1.z + b.z * w1, h1.w + b.w * w1);
        float4 h2 = hc_inout4[1280 + d4];
        hc_inout4[1280 + d4] = make_float4(h2.x + b.x * w2, h2.y + b.y * w2, h2.z + b.z * w2, h2.w + b.w * w2);
        float4 h3 = hc_inout4[1920 + d4];
        hc_inout4[1920 + d4] = make_float4(h3.x + b.x * w3, h3.y + b.y * w3, h3.z + b.z * w3, h3.w + b.w * w3);
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 5. Gated DeltaNet (`linear_attn`, 36 Layers): Causal Conv4+SiLU & Recurrent Rule
// ----------------------------------------------------------------------------
// Grid: `(40, 1)`, Block: `256` (`10,240` channels)
extern "C" __global__ void q38_gdn_conv_silu(
    const float* qkv_raw,                 // [10240]
    const float4* __restrict__ conv_w4,   // [10240] (`[w0, w1, w2, w3]`)
    float* conv_hist3,                    // [10240 * 3]
    float* qkv_conv_out) {                // [10240]
    const int c = blockIdx.x * 256 + threadIdx.x;
    float4 w = (c < 10240) ? conv_w4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    if (c < 10240) {
        float* h = conv_hist3 + c * 3;
        float h0 = h[0], h1 = h[1], h2 = h[2];
        float x = qkv_raw[c];
        h[0] = h1;
        h[1] = h2;
        h[2] = x;
        qkv_conv_out[c] = ptx_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
    }
    pdl_trigger();
}

// Both the serial and batched loops must round the key update before the FMA.
// nvcc can contract the other product when the recurrent state lives in registers.
__device__ __forceinline__ float gdn_update_value(float previous, float decay, float key, float delta) {
    return __fmaf_rn(previous, decay, __fmul_rn(key, delta));
}

// Grid: `(48, 1)`, Block: `128` (`1` CTA per V-head `vh = 0..47`, `1` thread per `dv = 0..127`!)
extern "C" __global__ void q38_gdn_recurrent_step(
    const float* qkv_conv,                // [10240]: `Q[2048], K[2048], V[6144]`
    const float* zba_buf,                 // [6240]:  `Z[6144], B[48], A[48]`
    const float* __restrict__ a_log,      // [48] (`f32`)
    const float* __restrict__ dt_bias,    // [48] (`f32`)
    const float* __restrict__ norm_w,     // [128] (`f32`, 1-centered `RMSNormGated`)
    int32_t use_sigmoid_gate,             // `1` = `sigmoid(z)`, `0` = `silu(z)`
    float* state_f32,                     // [48 * 128 * 128]
    float* gdn_out) {                     // [6144]
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_red[4];
    __shared__ float smem_gate[3]; // [decay, beta, inv_rms_out]

    const int vh = blockIdx.x;     // 0..47
    const int kh = vh / 3;         // 0..15
    const int dv = threadIdx.x;    // 0..127
    const int warp_id = dv >> 5;
    const int lane = dv & 31;
    const float nw_dv = norm_w[dv];
    const float al_vh = (dv == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (dv == 0) ? dt_bias[vh] : 0.0f;

    pdl_wait();

    float qv = qkv_conv[kh * 128 + dv];
    float kv = qkv_conv[2048 + kh * 128 + dv];
    float q_sq = warp_sum(qv * qv);
    float k_sq = warp_sum(kv * kv);
    if (lane == 0) smem_red[warp_id] = q_sq;
    __syncthreads();
    float q_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
    float q_inv = ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
    __syncthreads();
    if (lane == 0) smem_red[warp_id] = k_sq;
    __syncthreads();
    float k_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
    float k_inv = ptx_rsqrt(k_tot + 1e-6f);

    smem_q[dv] = qv * q_inv;
    smem_k[dv] = kv * k_inv;
    if (dv == 0) {
        float b_raw = zba_buf[6144 + vh];
        float a_raw = zba_buf[6192 + vh];
        float g = -ptx_exp(al_vh) * ptx_softplus(a_raw + dt_vh);
        smem_gate[0] = ptx_exp(g);
        smem_gate[1] = ptx_sigmoid(b_raw);
    }
    __syncthreads();

    const float decay = smem_gate[0];
    const float beta = smem_gate[1];
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < 128; ++dk) {
        kv_mem += (S_vh[dk * 128 + dv] * decay) * smem_k[dk];
    }
    const float v_val = qkv_conv[4096 + vh * 128 + dv];
    const float delta = (v_val - kv_mem) * beta;

    float out_v = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < 128; ++dk) {
        float s_new = gdn_update_value(S_vh[dk * 128 + dv], decay, smem_k[dk], delta);
        S_vh[dk * 128 + dv] = s_new;
        out_v += s_new * smem_q[dk];
    }

    float o_sq = warp_sum(out_v * out_v);
    if (lane == 0) smem_red[warp_id] = o_sq;
    __syncthreads();
    if (dv == 0) {
        float o_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        smem_gate[2] = ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();

    float z_val = zba_buf[vh * 128 + dv];
    float gate_act = use_sigmoid_gate ? ptx_sigmoid(z_val) : ptx_silu(z_val);
    gdn_out[vh * 128 + dv] = out_v * smem_gate[2] * nw_dv * gate_act;
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 6. QSA (`self_attn` + `indexer`, 12 Layers): Prep/RoPE/Block-Pool + Sparse GQA
// ----------------------------------------------------------------------------
// Grid: `(31, 1)`, Block: `256`
extern "C" __global__ void q38_qsa_prep_and_cache(
    const float* qsa_proj,                     // [13952]
    const float* __restrict__ q_norm_w,        // [256]
    const float* __restrict__ k_norm_w,        // [256]
    const float* __restrict__ idx_q_norm_w,    // [128]
    const float* __restrict__ idx_k_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* pos_ptr,
    float* q_rot_out,                          // [24, 256]
    float* q_gate_out,                         // [24, 256]
    uint16_t* k_cache_fp16,                    // [max_ctx, 512]
    uint16_t* v_cache_fp16,                    // [max_ctx, 512]
    float* idx_q_out,                          // [4, 128]
    float* idx_raw_k_cache,                    // [max_ctx, 128]
    float* idx_block_k_cache) {                // [max_ctx / 4, 128]
    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos_ptr;

    if (blk < 24) {
        const int h = blk;
        const float* src = qsa_proj + h * 512;
        q_gate_out[h * 256 + tid] = src[256 + tid];
        float v = src[tid];
        float sq = warp_sum(v * v);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) smem_red[0] = ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = v * smem_red[0] * q_norm_w[tid];
        __syncthreads();

        float out_v = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_v = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q_rot_out[h * 256 + tid] = out_v;
    } else if (blk < 26) {
        const int kh = blk - 24;
        const float kv = qsa_proj[12288 + kh * 256 + tid];
        const float vv = qsa_proj[12800 + kh * 256 + tid];
        v_cache_fp16[static_cast<size_t>(pos) * 512u + kh * 256 + tid] = f32_to_fp16_bits(vv);

        float sq = warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) smem_red[0] = ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = kv * smem_red[0] * k_norm_w[tid];
        __syncthreads();

        float out_k = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        k_cache_fp16[static_cast<size_t>(pos) * 512u + kh * 256 + tid] = f32_to_fp16_bits(out_k);
    } else if (blk < 30) {
        const int ih = blk - 26;
        float qv = 0.0f;
        if (tid < 128) {
            qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < 128) {
            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_out[ih * 128 + tid] = out_q;
        }
    } else {
        float rk = 0.0f;
        if (tid < 128) {
            rk = qsa_proj[13824 + tid];
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = rk;
        }
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int g_start = pos - 3;
            float pooled = 0.0f;
            if (tid < 128) {
                pooled = 0.25f * (
                    idx_raw_k_cache[static_cast<size_t>(g_start) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 1) * 128u + tid] +
                    idx_raw_k_cache[static_cast<size_t>(g_start + 2) * 128u + tid] +
                    rk);
                float sq = warp_sum(pooled * pooled);
                if (lane == 0) smem_red[warp_id] = sq;
            }
            __syncthreads();
            if (tid < 128) {
                float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
                float inv = ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
                smem_vec[tid] = pooled * inv * idx_k_norm_w[tid];
            }
            __syncthreads();
            if (tid < 128) {
                float out_bk = smem_vec[tid];
                if (tid < 64) {
                    int f_idx = tid & 31;
                    float s, c;
                    ptx_sincos_rope(g_start, inv_freq32[f_idx], &s, &c);
                    out_bk = (tid < 32)
                        ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                        : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
                }
                idx_block_k_cache[static_cast<size_t>(b_idx) * 128u + tid] = out_bk;
            }
        }
    }
    pdl_trigger();
}

// Long-context (`n_blocks > 512`) QSA Block Scorer + Top-512 Mask Builder
extern "C" __global__ void q38_qsa_score_blocks(
    const float4* idx_q4,                       // [4, 32]
    const float4* block_k4_cache,               // [n_blocks, 32]
    int32_t n_blocks,
    float* block_scores) {                      // [n_blocks]
    __shared__ float4 smem_q4[4][33];           // bank-padded!
    const int tid = threadIdx.x;
    pdl_wait();
    if (tid < 128) {
        smem_q4[tid >> 5][tid & 31] = idx_q4[tid];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x * 8 + warp_id;
    if (b < n_blocks) {
        float4 bk = block_k4_cache[static_cast<size_t>(b) * 32u + lane];
        float s_tot = 0.0f;
        #pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            float4 qv = smem_q4[ih][lane];
            float d = warp_sum(qv.x * bk.x + qv.y * bk.y + qv.z * bk.z + qv.w * bk.w);
            if (d > 0.0f) s_tot += d;
        }
        if (lane == 0) {
            block_scores[b] = s_tot * 0.08838834764831845f;
        }
    }
    pdl_trigger();
}

extern "C" __global__ void q38_qsa_select_top512(
    float* scores_scratch, // [n_blocks]
    int32_t n_blocks,
    int32_t* block_mask) { // [n_blocks]
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    for (int i = tid; i < n_blocks; i += 256) {
        block_mask[i] = 0;
    }
    __syncthreads();

    for (int sel = 0; sel < 512; ++sel) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = tid; i < n_blocks; i += 256) {
            float v = scores_scratch[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            smem_val[warp_id] = best_v;
            smem_idx[warp_id] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = smem_val[0];
            int fi = smem_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                    fv = smem_val[w];
                    fi = smem_idx[w];
                }
            }
            block_mask[fi] = 1;
            scores_scratch[fi] = -1e30f;
        }
        __syncthreads();
    }
    pdl_trigger();
}

// 8-Warp Split-KV QSA GQA (`Grid (24, 1)`, `Block 256`, `head_dim = 256`, `128`-bit `uint4` FP16 loads!)
extern "C" __global__ void q38_qsa_attn(
    const float* q_rot,                         // [24, 256]
    const float* q_gate,                        // [24, 256]
    const uint4* k_cache_u128,                  // [max_ctx, 2, 32]
    const uint4* v_cache_u128,                  // [max_ctx, 2, 32]
    const int32_t* block_mask,                  // nullable when `use_mask == 0`
    const int32_t* pos_ptr,
    int32_t use_mask,
    float* attn_out) {                          // [24, 256]
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const int h = blockIdx.x;   // 0..23
    const int kvh = h / 12;     // 0..1 (`12:1` GQA!)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos_ptr;
    const int n = pos + 1;
    const int complete_toks = (n >> 2) << 2;

    const float* qh = q_rot + h * 256 + lane * 8;
    const float scale = 0.0625f; // 1 / sqrt(256)
    const float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
    const float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int j = warp_id; j < n; j += 8) {
        if (use_mask && j < complete_toks && block_mask[j >> 2] == 0) {
            continue;
        }
        const size_t kv_off = (static_cast<size_t>(j) * 2u + kvh) * 32u + lane;
        uint4 kp = k_cache_u128[kv_off];
        float dot = q0 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x & 0xFFFFu))
                  + q1 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x >> 16))
                  + q2 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y & 0xFFFFu))
                  + q3 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y >> 16))
                  + q4 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z & 0xFFFFu))
                  + q5 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z >> 16))
                  + q6 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w & 0xFFFFu))
                  + q7 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w >> 16));
        dot = warp_sum(dot);

        float m_new = (dot > m_w) ? dot : m_w;
        float alpha = (l_w == 0.0f) ? 0.0f : ptx_exp(m_w - m_new);
        float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        uint4 vp = v_cache_u128[kv_off];
        o0 = o0 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
        o1 = o1 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
        o2 = o2 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
        o3 = o3 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
        o4 = o4 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
        o5 = o5 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
        o6 = o6 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
        o7 = o7 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    const int base_d = lane * 8;
    smem_o[warp_id][base_d + 0] = o0;
    smem_o[warp_id][base_d + 1] = o1;
    smem_o[warp_id][base_d + 2] = o2;
    smem_o[warp_id][base_d + 3] = o3;
    smem_o[warp_id][base_d + 4] = o4;
    smem_o[warp_id][base_d + 5] = o5;
    smem_o[warp_id][base_d + 6] = o6;
    smem_o[warp_id][base_d + 7] = o7;
    __syncthreads();

    float m_max = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (smem_m[w] > m_max) m_max = smem_m[w];
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
        denom += smem_l[w] * s;
        sum_d += smem_o[w][tid] * s;
    }
    float g = ptx_sigmoid(q_gate[h * 256 + tid]);
    attn_out[h * 256 + tid] = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    pdl_trigger();
}

// Issue #1347: 4-step KV prefetch unrolling (`u4`, `0-ULP` exact order, `<= 64 regs / 0 spills`) for `q38_qsa_attn`.
extern "C" __global__ void __launch_bounds__(256, 4) q38_qsa_attn_u4(
    const float* q_rot,
    const float* q_gate,
    const uint4* k_cache_u128,
    const uint4* v_cache_u128,
    const int32_t* block_mask,
    const int32_t* pos_ptr,
    int32_t use_mask,
    float* attn_out) {
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const int h = blockIdx.x;
    const int kvh = h / 12;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos_ptr;
    const int n = pos + 1;
    const int complete_toks = (n >> 2) << 2;

    const float* qh = q_rot + h * 256 + lane * 8;
    const float scale = 0.0625f;
    const float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
    const float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    auto step_kv = [&](const uint4 kp, size_t off) {
        float dot = q0 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x & 0xFFFFu))
                  + q1 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x >> 16))
                  + q2 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y & 0xFFFFu))
                  + q3 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y >> 16))
                  + q4 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z & 0xFFFFu))
                  + q5 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z >> 16))
                  + q6 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w & 0xFFFFu))
                  + q7 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w >> 16));
        dot = warp_sum(dot);
        float m_new = (dot > m_w) ? dot : m_w;
        float alpha = (l_w == 0.0f) ? 0.0f : ptx_exp(m_w - m_new);
        float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        uint4 vp = v_cache_u128[off];
        o0 = o0 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
        o1 = o1 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
        o2 = o2 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
        o3 = o3 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
        o4 = o4 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
        o5 = o5 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
        o6 = o6 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
        o7 = o7 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
    };

    int j = warp_id;
    while (j < n) {
        size_t off0 = 0, off1 = 0, off2 = 0, off3 = 0;
        int cnt = 0;
        while (j < n && cnt < 4) {
            if (!(use_mask && j < complete_toks && block_mask[j >> 2] == 0)) {
                size_t o = (static_cast<size_t>(j) * 2u + kvh) * 32u + lane;
                if (cnt == 0) off0 = o;
                else if (cnt == 1) off1 = o;
                else if (cnt == 2) off2 = o;
                else off3 = o;
                ++cnt;
            }
            j += 8;
        }
        if (cnt == 0) break;
        uint4 kp0 = k_cache_u128[off0];
        uint4 kp1 = (cnt > 1) ? k_cache_u128[off1] : kp0;
        uint4 kp2 = (cnt > 2) ? k_cache_u128[off2] : kp0;
        uint4 kp3 = (cnt > 3) ? k_cache_u128[off3] : kp0;
        step_kv(kp0, off0);
        if (cnt > 1) step_kv(kp1, off1);
        if (cnt > 2) step_kv(kp2, off2);
        if (cnt > 3) step_kv(kp3, off3);
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    const int base_d = lane * 8;
    smem_o[warp_id][base_d + 0] = o0;
    smem_o[warp_id][base_d + 1] = o1;
    smem_o[warp_id][base_d + 2] = o2;
    smem_o[warp_id][base_d + 3] = o3;
    smem_o[warp_id][base_d + 4] = o4;
    smem_o[warp_id][base_d + 5] = o5;
    smem_o[warp_id][base_d + 6] = o6;
    smem_o[warp_id][base_d + 7] = o7;
    __syncthreads();

    float m_max = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (smem_m[w] > m_max) m_max = smem_m[w];
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
        denom += smem_l[w] * s;
        sum_d += smem_o[w][tid] * s;
    }
    float g = ptx_sigmoid(q_gate[h * 256 + tid]);
    attn_out[h * 256 + tid] = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 7. `512`-Expert BF16 Router + Exact Softmax Top-10 + Unified `k = 0..10` MoE
// ----------------------------------------------------------------------------
// Grid: `(64, 1)`, Block: `256` (`8` rows/CTA -> `512` BF16 router logits, bank-conflict-free!)
extern "C" __global__ void q38_bf16_router_512(
    const uint4* __restrict__ w_bf16_u128, // [512, 320]
    const float4* x4,                      // [640]
    float* logits512) {                    // [512]
    __shared__ float4 smem_x9[80 * 9];     // `11,520` B SMEM -> `5` CTAs/SM, `0` bank conflict!
    const int tid = threadIdx.x;
    pdl_wait();
    for (int i = tid; i < 640; i += 256) {
        smem_x9[(i >> 3) * 9 + (i & 7)] = x4[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < kExp) {
        const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row) * 320u;
        float a0 = 0.0f, a1 = 0.0f;
        for (int c8 = lane; c8 < 320; c8 += 32) {
            uint4 pk = w_row[c8];
            const int idx4 = c8 * 2;
            const int base9 = (idx4 >> 3) * 9 + (idx4 & 7);
            float4 u = smem_x9[base9];
            float4 v = smem_x9[base9 + 1];
            a0 += bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                + bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                + bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                + bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
            a1 += bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                + bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                + bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                + bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
        }
        float acc = warp_sum(a0 + a1);
        if (lane == 0) logits512[row] = acc;
    }
    pdl_trigger();
}

// Grid: `(1, 1)`, Block: `256` (`2` experts/thread -> Softmax + Top-10 + `norm_topk_prob`)
extern "C" __global__ void q38_softmax_topk10(
    const float* logits512,
    int32_t* sel_ids10,  // [10]
    float* sel_wts11) {  // [11]
    __shared__ unsigned ranked[10][8];
    __shared__ int ranked_id[10][8];
    __shared__ float maximum;
    __shared__ float smem_red[8];
    __shared__ float smem_topw[10];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    float v0 = logits512[tid * 2];
    float v1 = logits512[tid * 2 + 1];
    float m = fmaxf(v0, v1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
    }
    if (lane == 0) smem_red[warp_id] = m;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < 8) ? smem_red[lane] : -1e30f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
        }
        if (lane == 0) maximum = bm;
    }
    __syncthreads();
    const float max_l = maximum;

    float e0 = ptx_exp(v0 - max_l);
    float e1 = ptx_exp(v1 - max_l);
    float es = warp_sum(e0 + e1);
    if (lane == 0) smem_red[warp_id] = es;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem_red[0] = ptx_rcp(tot);
    }
    __syncthreads();
    const float inv_z = smem_red[0];
    // Probabilities are nonnegative. Reserve key zero for exhausted candidates
    // so underflowed probabilities remain eligible in ascending expert order.
    unsigned p0 = __float_as_uint(e0 * inv_z) + 1u;
    unsigned p1 = __float_as_uint(e1 * inv_z) + 1u;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const unsigned local = max(p0, p1);
        const unsigned best = __reduce_max_sync(0xffffffffu, local);
        const int winner = __ffs(__ballot_sync(0xffffffffu, local == best)) - 1;
        if (lane == winner) {
            const bool second = p1 > p0;
            ranked[k][warp_id] = best;
            ranked_id[k][warp_id] = 2 * tid + int(second);
            if (second) p1 = 0; else p0 = 0;
        }
    }
    __syncthreads();
    // Merge eight sorted lists. Lower warp and lane indices break ties.
    if (warp_id == 0) {
        int cursor = 0;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const unsigned key = lane < 8 ? ranked[cursor][lane] : 0;
            const unsigned best = __reduce_max_sync(0xffffffffu, key);
            const int winner = __ffs(__ballot_sync(0xffffffffu, key == best)) - 1;
            const float probability = __uint_as_float(best - 1u);
            sum += probability;
            if (lane == winner) {
                sel_ids10[k] = ranked_id[cursor][lane];
                smem_topw[k] = probability;
                ++cursor;
            }
        }
        __syncwarp();
        if (lane < kTopK)
            sel_wts11[lane] = smem_topw[lane] * ptx_rcp(fmaxf(sum, 1e-20f));
    }
    pdl_trigger();
}

// Original ABI preserved (`Grid (160, 11)`, `Block 256`), upgraded with bank-conflict-free `smem_x9` (`5` CTAs/SM!)
extern "C" __global__ void q38_moe_up_swiglu11(
    const uint4* __restrict__ sw_gate_w,     // [512, 640, 80]
    const uint32_t* __restrict__ sw_gate_sc, // [512, 640, 40]
    const uint32_t* __restrict__ sw_gate_bi, // [512, 640, 40]
    const uint4* __restrict__ sw_up_w,       // [512, 640, 80]
    const uint32_t* __restrict__ sw_up_sc,   // [512, 640, 40]
    const uint32_t* __restrict__ sw_up_bi,   // [512, 640, 40]
    const uint4* __restrict__ sh_gu_gate_w,  // [1281, 80]
    const uint32_t* __restrict__ sh_gu_sc,   // [1281, 40]
    const uint32_t* __restrict__ sh_gu_bi,   // [1281, 40]
    const float4* x4,                        // [640]
    const int32_t* sel_ids10,                // [10]
    int32_t is_compact,
    float* sel_wts11,                        // [11]
    float* act11_out) {                      // [11, 640]
    __shared__ float4 smem_x9[80 * 9];       // `11,520` B SMEM -> `5` CTAs/SM!
    __shared__ float smem_gu[8];

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(x4, smem_x9, 80, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;
    const int m = blockIdx.x * 4 + (warp_id >> 1);
    const int is_up = warp_id & 1;

    if (k < kTopK) {
        const int ex = is_compact ? k : sel_ids10[k];
        const size_t row = static_cast<size_t>(ex) * kMoeFf + m;
        const uint4* w_ptr = (is_up ? sw_up_w : sw_gate_w) + row * 80u;
        const uint32_t* sc_ptr = (is_up ? sw_up_sc : sw_gate_sc) + row * 40u;
        const uint32_t* bi_ptr = (is_up ? sw_up_bi : sw_gate_bi) + row * 40u;
        float dot = warp_dot_q4_row_smem9(w_ptr, sc_ptr, bi_ptr, smem_x9, 80, lane);
        if (lane == 0) smem_gu[warp_id] = dot;
    } else {
        const size_t row = static_cast<size_t>(is_up * kMoeFf + m);
        float dot = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, row, 80, smem_x9, lane);
        if (lane == 0) smem_gu[warp_id] = dot;

        if (blockIdx.x == 0 && warp_id == 0) {
            float sg = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, 1280u, 80, smem_x9, lane);
            if (lane == 0) sel_wts11[10] = ptx_sigmoid(sg);
        }
    }
    __syncthreads();

    if (lane == 0 && is_up == 0) {
        float g = smem_gu[warp_id];
        float u = smem_gu[warp_id + 1];
        act11_out[k * kMoeFf + m] = ptx_silu(g) * u;
    }
    pdl_trigger();
}

struct Z24ExpertProj {
    const uint4* w;
    const uint32_t* sb_lo;
    const uint32_t* sb_hi;
    size_t row_offset;
};

// Uniform runtime support for both contiguous Z24 slabs (`sb_lo != nullptr`) and per-expert
// `Mixed` pointer tables (`sb_lo == nullptr`, `w_or_table` = `[512]` `CUdeviceptr` table of `972,800 B` records).
__device__ __forceinline__ Z24ExpertProj resolve_z24_expert_proj(
    const uint4* w_or_table,
    const uint32_t* sb_lo,
    const uint32_t* sb_hi,
    int ex,
    size_t rows_per_ex,
    int row_in_ex) {
    if (sb_lo == nullptr) {
        const uint4* rec_w = reinterpret_cast<const uint4* const*>(w_or_table)[ex];
        const uint32_t* rec_lo = reinterpret_cast<const uint32_t*>(rec_w + 51200u);
        return {rec_w, rec_lo, rec_lo + 25600u, static_cast<size_t>(row_in_ex)};
    }
    return {w_or_table, sb_lo, sb_hi, static_cast<size_t>(ex) * rows_per_ex + static_cast<size_t>(row_in_ex)};
}

// `0-ULP` 24-bit `(scale, bias)` (`Z24`) `moe_up_swiglu11` — Fused `(gate, up)` per warp!
// `Grid (80, 11)` (`880` CTAs), `Block 256` (`8` `(gate, up)` pairs/CTA, `5` CTAs/SM):
// halves `smem_x9` reads, doubles weight-load ILP, eliminates `smem_gu` and 2nd `__syncthreads()`!
extern "C" __global__ __launch_bounds__(256, 5) void q38_moe_up_swiglu11_z24(
    const uint4* __restrict__ sw_gate_w,         // [512, 640, 80]
    const uint32_t* __restrict__ sw_gate_sb_lo,  // [512 * 640 * 40]
    const uint32_t* __restrict__ sw_gate_sb_hi,  // [512 * 640 * 20]
    const uint4* __restrict__ sw_up_w,           // [512, 640, 80]
    const uint32_t* __restrict__ sw_up_sb_lo,    // [512 * 640 * 40]
    const uint32_t* __restrict__ sw_up_sb_hi,    // [512 * 640 * 20]
    uint32_t packed_bases_m1,                    // `[gate_sc | (gate_bi<<8) | (up_sc<<16) | (up_bi<<24)]`
    const uint4* __restrict__ sh_gu_gate_w,      // [1281, 80]
    const uint32_t* __restrict__ sh_gu_sc,       // [1281, 40]
    const uint32_t* __restrict__ sh_gu_bi,       // [1281, 40]
    const float4* x4,                            // [640]
    const int32_t* sel_ids10,                    // [10]
    float* sel_wts11,                            // [11]
    float* act11_out) {                          // [11, 640]
    __shared__ float4 smem_x9[80 * 9];           // `11,520` B SMEM -> `5` CTAs/SM!

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(x4, smem_x9, 80, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;
    const int m = blockIdx.x * 8 + warp_id;

    if (k < kTopK) {
        const int ex = sel_ids10[k];
        float vg;
        {
            const Z24ExpertProj pg = resolve_z24_expert_proj(
                sw_gate_w, sw_gate_sb_lo, sw_gate_sb_hi, ex, kMoeFf, m);
            vg = warp_dot_q4_row_z24_smem9(
                pg.w + pg.row_offset * 80u,
                pg.sb_lo,
                pg.sb_hi,
                pg.row_offset * 80u,
                packed_bases_m1 & 0xFFu,
                (packed_bases_m1 >> 8) & 0xFFu,
                smem_x9,
                80,
                lane);
        }
        float vu;
        {
            const Z24ExpertProj pu = resolve_z24_expert_proj(
                sw_up_w, sw_up_sb_lo, sw_up_sb_hi, ex, kMoeFf, m);
            vu = warp_dot_q4_row_z24_smem9(
                pu.w + pu.row_offset * 80u,
                pu.sb_lo,
                pu.sb_hi,
                pu.row_offset * 80u,
                (packed_bases_m1 >> 16) & 0xFFu,
                (packed_bases_m1 >> 24) & 0xFFu,
                smem_x9,
                80,
                lane);
        }
        if (lane == 0) {
            act11_out[k * kMoeFf + m] = ptx_silu(vg) * vu;
        }
    } else {
        float vg = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, static_cast<size_t>(m), 80, smem_x9, lane);
        float vu = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, static_cast<size_t>(kMoeFf + m), 80, smem_x9, lane);
        if (lane == 0) {
            act11_out[k * kMoeFf + m] = ptx_silu(vg) * vu;
        }
        if (blockIdx.x == 0 && warp_id == 0) {
            float sg = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, 1280u, 80, smem_x9, lane);
            if (lane == 0) sel_wts11[10] = ptx_sigmoid(sg);
        }
    }
    pdl_trigger();
}

// Original ABI preserved (`Grid (320, 1)`, `Block 256`), upgraded with bank-conflict-free `smem_a9`!
extern "C" __global__ void q38_moe_down_combine11(
    const uint4* __restrict__ sw_down_w,     // [512, 2560, 20]
    const uint32_t* __restrict__ sw_down_sc, // [512, 2560, 10]
    const uint32_t* __restrict__ sw_down_bi, // [512, 2560, 10]
    const uint4* __restrict__ sh_down_w,     // [2560, 20]
    const uint32_t* __restrict__ sh_down_sc, // [2560, 10]
    const uint32_t* __restrict__ sh_down_bi, // [2560, 10]
    const float4* act11_x4,                  // [11, 160]
    const int32_t* sel_ids10,                // [10]
    int32_t is_compact,
    const float* sel_wts11,                  // [11]
    float* moe_out) {                        // [2560]
    __shared__ float4 smem_a9[11 * 20 * 9];  // `31,680` B SMEM -> `2` CTAs/SM under 64 KiB carveout!

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(act11_x4, smem_a9, 11 * 20, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < kD) {
        float sum_y = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            const int ex = is_compact ? k : sel_ids10[k];
            const size_t r_idx = static_cast<size_t>(ex) * kD + row;
            float dot = warp_dot_q4_row_smem9(
                sw_down_w + r_idx * 20u,
                sw_down_sc + r_idx * 10u,
                sw_down_bi + r_idx * 10u,
                smem_a9 + k * 20 * 9,
                20,
                lane);
            sum_y += dot * sel_wts11[k];
        }
        {
            float sh_dot = shared_warp_dot(sh_down_w, sh_down_sc, sh_down_bi, row, 20, smem_a9 + 10 * 20 * 9, lane);
            sum_y += sh_dot * sel_wts11[10];
        }
        if (lane == 0) {
            moe_out[row] = sum_y;
        }
    }
    pdl_trigger();
}

// `0-ULP` Z24 `moe_down_combine11` with `100%` SM saturation & `100%` lane utilization:
// `4` lanes/row × `8` rows/warp, `4` warps split `k = 0..2`, `3..5`, `6..8`, `9..10` (`<= 3` experts/warp!)
// -> `8` rows/CTA, `Grid = (320, 1)` (`2.91` CTAs/SM across `110` SMs, `0` idle SMs!), `Block = 128`,
// `ld.global.cs.v4.u32` streaming loads, exact `(0..4) + (5..10)` `0-ULP` reduction order!
extern "C" __global__ __launch_bounds__(128, 2) void q38_moe_down_combine11_z24(
    const uint4* __restrict__ sw_down_w,         // [512, 2560, 20]
    const uint32_t* __restrict__ sw_down_sb_lo,  // [512 * 2560 * 10]
    const uint32_t* __restrict__ sw_down_sb_hi,  // [512 * 2560 * 5]
    uint32_t down_bases_m1,                      // `[down_sc_m1 | (down_bi_m1 << 8)]`
    const uint4* __restrict__ sh_down_w,         // [2560, 20]
    const uint32_t* __restrict__ sh_down_sc,     // [2560, 10]
    const uint32_t* __restrict__ sh_down_bi,     // [2560, 10]
    const float4* act11_x4,                      // [11, 160]
    const int32_t* sel_ids10,                    // [10]
    const float* sel_wts11,                      // [11]
    float* moe_out) {                            // [2560]
    __shared__ float4 smem_a9[11 * 20 * 9];      // `31,680` B <= `31,744` B (`2` CTAs/SM under `64 KiB` carveout!)

    const int tid = threadIdx.x;
    pdl_wait();
    // 128-thread cooperative stage of `11 * 20 = 220` groups (`1,760` float4s)
    for (int g = tid; g < 11 * 20; g += 128) {
        const float4* src = act11_x4 + static_cast<size_t>(g) * 8u;
        float4* dst = smem_a9 + static_cast<size_t>(g) * 9u;
        float s_even[4], s_odd[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v0 = src[i * 2];
            float4 v1 = src[i * 2 + 1];
            dst[i * 2] = v0;
            dst[i * 2 + 1] = v1;
            s_even[i] = (v0.x + v0.y) + (v0.z + v0.w);
            s_odd[i] = (v1.x + v1.y) + (v1.z + v1.w);
        }
        float grp_sum = ((s_even[0] + s_even[2]) + (s_even[1] + s_even[3]))
                      + ((s_odd[0] + s_odd[2]) + (s_odd[1] + s_odd[3]));
        dst[8] = make_float4(grp_sum, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int warp_id = tid >> 5;                // 0..3
    const int lane = tid & 31;
    const int sub_row = lane >> 2;               // 0..7 (`8` rows/CTA!)
    const int sub_lane = lane & 3;               // 0..3 (`4` lanes/row -> `5` iters = `20` groups, `0` idle lanes!)
    const int row = blockIdx.x * 8 + sub_row;

    const uint32_t base_sc_m1 = down_bases_m1 & 0xFFu;
    const uint32_t base_bi_m1 = (down_bases_m1 >> 8) & 0xFFu;

    // 4-warp balanced split: warp 0 -> k=0..2, warp 1 -> k=3..5, warp 2 -> k=6..8, warp 3 -> k=9..10
    float k_vals[3] = {0.0f, 0.0f, 0.0f};
    const int k_start = warp_id * 3;
    const int k_cnt = (warp_id == 3) ? 2 : 3;

    if (row < kD) {
        const uint32_t lane4_mask = 0xFu << (sub_row * 4);
        #pragma unroll
        for (int ki = 0; ki < 3; ++ki) {
            if (ki >= k_cnt) break;
            const int k = k_start + ki;
            if (k < kTopK) {
                const int ex = sel_ids10[k];
                const float wt = sel_wts11[k];
                const Z24ExpertProj p = resolve_z24_expert_proj(
                    sw_down_w, sw_down_sb_lo, sw_down_sb_hi, ex, kD, row);
                const uint4* rw = p.w + p.row_offset * 20u;
                const size_t g_base = p.row_offset * 20u;
                const float4* a_k = smem_a9 + k * 20 * 9;

                float dot = 0.0f;
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int g = it * 4 + sub_lane;
                    uint4 pk;
                    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w)
                                 : "l"(rw + g));
                    float sc, bi;
                    load_z24_sb_pair(
                        p.sb_lo,
                        p.sb_hi,
                        g_base + static_cast<size_t>(g),
                        base_sc_m1,
                        base_bi_m1,
                        &sc,
                        &bi);
                    dot += dot_q4_group32_smem9(pk, sc, bi, a_k + g * 9);
                }
                dot += __shfl_xor_sync(lane4_mask, dot, 2);
                dot += __shfl_xor_sync(lane4_mask, dot, 1);
                k_vals[ki] = dot * wt;
            } else {
                const float4* a_sh = smem_a9 + 10 * 20 * 9;
                float sh_dot = 0.0f;
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int g = it * 4 + sub_lane;
                    sh_dot += shared_group_dot(sh_down_w, sh_down_sc, sh_down_bi, row * 20u + g, a_sh + g * 9);
                }
                sh_dot += __shfl_xor_sync(lane4_mask, sh_dot, 2);
                sh_dot += __shfl_xor_sync(lane4_mask, sh_dot, 1);
                k_vals[ki] = sh_dot * sel_wts11[10];
            }
        }
    }
    __syncthreads();

    // Reuse `smem_a9` as `float smem_k[11][8]` (`352 B`) for exact `0-ULP` `(0..4) + (5..10)` sum!
    float* smem_k = reinterpret_cast<float*>(smem_a9);
    if (sub_lane == 0 && row < kD) {
        #pragma unroll
        for (int ki = 0; ki < 3; ++ki) {
            if (ki < k_cnt) {
                smem_k[(k_start + ki) * 8 + sub_row] = k_vals[ki];
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && sub_lane == 0 && row < kD) {
        float s0 = ((((smem_k[0 * 8 + sub_row] + smem_k[1 * 8 + sub_row])
                    + smem_k[2 * 8 + sub_row])
                    + smem_k[3 * 8 + sub_row])
                    + smem_k[4 * 8 + sub_row]);
        float s1 = (((((smem_k[5 * 8 + sub_row] + smem_k[6 * 8 + sub_row])
                    + smem_k[7 * 8 + sub_row])
                    + smem_k[8 * 8 + sub_row])
                    + smem_k[9 * 8 + sub_row])
                    + smem_k[10 * 8 + sub_row]);
        moe_out[row] = s0 + s1;
    }
    pdl_trigger();
}

// ----------------------------------------------------------------------------
// 8. Greedy ArgMax (`248,320` Vocab) + `*pos_ptr += 1`
// ----------------------------------------------------------------------------
// Original ABI preserved (`Grid (1, 1)`, `Block 256`)
extern "C" __global__ void q38_argmax_and_inc_pos(
    const float* logits,
    int32_t* out_tok,
    int32_t* pos_ptr) {
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < kVocab; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_val[warp_id] = best_v;
        smem_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = smem_val[0];
        int fi = smem_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                fv = smem_val[w];
                fi = smem_idx[w];
            }
        }
        *out_tok = fi;
        *pos_ptr += 1;
    }
    pdl_trigger();
}

// Fast `1024`-thread `float4` ArgMax (`Grid (1, 1)`, `Block 1024` -> `62,080` `LDG.E.128`s, `7.5x` faster!)
extern "C" __global__ void q38_argmax_fast(
    const float4* logits4, // [62080] (`248,320` floats)
    int32_t* out_tok,
    int32_t* pos_ptr) {
    __shared__ float smem_val[32];
    __shared__ int smem_idx[32];

    const int tid = threadIdx.x; // 0..1023
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    float best_v = -1e30f;
    int best_i = 0;
    for (int i4 = tid; i4 < (kVocab / 4); i4 += 1024) {
        float4 v4 = logits4[i4];
        const int base = i4 * 4;
        if (v4.x > best_v) { best_v = v4.x; best_i = base; }
        if (v4.y > best_v) { best_v = v4.y; best_i = base + 1; }
        if (v4.z > best_v) { best_v = v4.z; best_i = base + 2; }
        if (v4.w > best_v) { best_v = v4.w; best_i = base + 3; }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_val[warp_id] = best_v;
        smem_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
        float fv = smem_val[lane];
        int fi = smem_idx[lane];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, fi, mask);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            *out_tok = fi;
            *pos_ptr += 1;
        }
    }
    pdl_trigger();
}

extern "C" __global__ void q38_inc_pos(int32_t* pos_ptr) {
    pdl_wait();
    if (threadIdx.x == 0) {
        *pos_ptr += 1;
    }
    pdl_trigger();
}

// ============================================================================
// 9. `0-ULP` Multi-Token Batched Prefill & Speculative Verify Suite (`1 <= B <= 64`)
//    Every kernel below preserves the exact floating-point reduction tree of its
//    `B = 1` counterpart while amortizing GDDR7 / PCIe weight reads across `B` rows.
// ============================================================================

// Grid: `(10, B)`, Block: `256`
extern "C" __global__ void q38_embed_init_hc4_batch(
    const uint4* __restrict__ w_u128,      // [vocab, 80]
    const uint32_t* __restrict__ sc_u32,   // [vocab, 40]
    const uint32_t* __restrict__ bi_u32,   // [vocab, 40]
    const int32_t* tokens_ptr,             // [B]
    float* out_hc_batch) {                 // [B, 10240]
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    pdl_wait();
    if (d < kD) {
        const int tok = tokens_ptr[b];
        const int g = d >> 5;
        const int sub = d & 31;
        const int w_idx = sub >> 3;
        const int sh = (sub & 7) * 4;

        const uint4 pk = w_u128[static_cast<size_t>(tok) * 80u + g];
        uint32_t word = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        float sc = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(tok) * 40u, g);
        float bi = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(tok) * 40u, g);
        float val = __fmaf_rn(static_cast<float>((word >> sh) & 0xFu), sc, bi);

        float* dst = out_hc_batch + static_cast<size_t>(b) * kHcD;
        dst[d] = val;
        dst[kD + d] = val;
        dst[2 * kD + d] = val;
        dst[3 * kD + d] = val;
    }
    pdl_trigger();
}

__device__ __forceinline__ void stage_x_groups_tk33(
    const float4* x4,
    float4 (*smem_k)[33],
    int n_groups,
    int tid) {
    if (tid < 256) {
        const int g = tid >> 3;
        const int sub = tid & 7;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < n_groups) {
            v = x4[tid];
            smem_k[sub][g] = v;
        }
        float s = (v.x + v.y) + (v.z + v.w);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (g < n_groups && sub == 0) {
            smem_k[8][g] = make_float4(s, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void accum_q4_group32_tk33_multi(
    uint4 pk,
    float sc,
    float bi,
    const float4 (*smem_x)[9][33],
    int n_b,
    int lane,
    float* acc) {
    float a0[MAX_T], a1[MAX_T], a2[MAX_T], a3[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        a0[t] = 0.0f;
        a1[t] = 0.0f;
        a2[t] = 0.0f;
        a3[t] = 0.0f;
    }
    #pragma unroll
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        const uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        const float q0 = static_cast<float>(w & 0xFu);
        const float q1 = static_cast<float>((w >> 4) & 0xFu);
        const float q2 = static_cast<float>((w >> 8) & 0xFu);
        const float q3 = static_cast<float>((w >> 12) & 0xFu);
        const float q4 = static_cast<float>((w >> 16) & 0xFu);
        const float q5 = static_cast<float>((w >> 20) & 0xFu);
        const float q6 = static_cast<float>((w >> 24) & 0xFu);
        const float q7 = static_cast<float>((w >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_b) {
                const float4 x0 = smem_x[t][w_idx * 2][lane];
                const float4 x1 = smem_x[t][w_idx * 2 + 1][lane];
                a0[t] = __fmaf_rn(q0, x0.x, a0[t]);
                a1[t] = __fmaf_rn(q1, x0.y, a1[t]);
                a2[t] = __fmaf_rn(q2, x0.z, a2[t]);
                a3[t] = __fmaf_rn(q3, x0.w, a3[t]);
                a0[t] = __fmaf_rn(q4, x1.x, a0[t]);
                a1[t] = __fmaf_rn(q5, x1.y, a1[t]);
                a2[t] = __fmaf_rn(q6, x1.z, a2[t]);
                a3[t] = __fmaf_rn(q7, x1.w, a3[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_b) {
            const float dot_nx = (a0[t] + a1[t]) + (a2[t] + a3[t]);
            acc[t] += __fmaf_rn(dot_nx, sc, bi * smem_x[t][8][lane].x);
        }
    }
}

// `0-ULP` High-Throughput Batched Q4 GEMM (`Block = 512`, `32` rows/CTA = `2` rows/warp, `8` tokens/tile, `38,016` B SMEM!)
// Unpacks Q4 nibbles ONCE per group and reuses across all `t = 0..7`!
// Grid: `(ceil(rows / 32), ceil(b_count / 9))`, Block: `512`
extern "C" __global__ void q38_q4_gemm_b8(
    const uint4* __restrict__ w_u128,      // [rows, cols / 32]
    const uint32_t* __restrict__ sc_u32,   // [rows, cols / 64]
    const uint32_t* __restrict__ bi_u32,   // [rows, cols / 64]
    const float4* x4_batch,                // [b_count, cols / 4]
    float* y_batch,                        // [b_count, rows]
    int32_t rows,
    int32_t cols,
    int32_t b_count,
    int32_t post_mode) {
    __shared__ float4 smem_x[9][9][33];    // `42,768` B SMEM (`0` write & `0` read bank conflicts, single-pass `B <= 9`!)

    const int tid = threadIdx.x;           // 0..511
    const int warp_id = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 32 + warp_id * 2;
    const int row1 = row0 + 1;
    const int b_base = blockIdx.y * 9;
    const int n_b = ((b_count - b_base) < 9) ? (b_count - b_base) : 9;
    const int n_groups = cols >> 5;
    const int cols4 = cols >> 2;
    const int sc_stride_u32 = cols >> 6;

    pdl_wait();
    float acc0[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g_base = 0; g_base < n_groups; g_base += 32) {
        const int tile_groups = ((n_groups - g_base) < 32) ? (n_groups - g_base) : 32;
        for (int t = 0; t < n_b; ++t) {
            const float4* src_t = x4_batch + static_cast<size_t>(b_base + t) * cols4 + g_base * 8;
            stage_x_groups_tk33(src_t, smem_x[t], tile_groups, tid);
        }
        __syncthreads();

        const int g = g_base + lane;
        if (g < n_groups) {
            if (row0 < rows) {
                const uint4 pk0 = w_u128[static_cast<size_t>(row0) * n_groups + g];
                const float sc0 = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row0) * sc_stride_u32, g);
                const float bi0 = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row0) * sc_stride_u32, g);
                accum_q4_group32_tk33_multi<9>(pk0, sc0, bi0, smem_x, n_b, lane, acc0);
            }
            if (row1 < rows) {
                const uint4 pk1 = w_u128[static_cast<size_t>(row1) * n_groups + g];
                const float sc1 = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row1) * sc_stride_u32, g);
                const float bi1 = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row1) * sc_stride_u32, g);
                accum_q4_group32_tk33_multi<9>(pk1, sc1, bi1, smem_x, n_b, lane, acc1);
            }
        }
        __syncthreads();
    }

    if (row0 < rows) {
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            if (t < n_b) {
                float v = warp_sum(acc0[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(b_base + t) * rows + row0] = v;
                }
            }
        }
    }
    if (row1 < rows) {
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            if (t < n_b) {
                float v = warp_sum(acc1[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(b_base + t) * rows + row1] = v;
                }
            }
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ void stage_x_groups_tk17(
    const float4* x4,
    float4 (*smem_k)[17],
    int n_groups,
    int local_tid) {
    const int g = local_tid >> 3;       // 0..15
    const int sub = local_tid & 7;      // 0..7
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (g < n_groups) {
        v = x4[local_tid];
        smem_k[sub][g] = v;
    }
    float s = (v.x + v.y) + (v.z + v.w);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    if (sub == 0) {
        smem_k[8][g] = make_float4(s, 0.0f, 0.0f, 0.0f);
    }
}

template <int MAX_T>
__device__ __forceinline__ void accum_q4_group32_tk17_multi(
    uint4 pk,
    float sc,
    float bi,
    const float4 (*smem_x)[9][17],
    int n_b,
    int h_lane,
    float* acc) {
    float a0[MAX_T], a1[MAX_T], a2[MAX_T], a3[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        a0[t] = 0.0f;
        a1[t] = 0.0f;
        a2[t] = 0.0f;
        a3[t] = 0.0f;
    }
    #pragma unroll
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        const uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        const float q0 = static_cast<float>(w & 0xFu);
        const float q1 = static_cast<float>((w >> 4) & 0xFu);
        const float q2 = static_cast<float>((w >> 8) & 0xFu);
        const float q3 = static_cast<float>((w >> 12) & 0xFu);
        const float q4 = static_cast<float>((w >> 16) & 0xFu);
        const float q5 = static_cast<float>((w >> 20) & 0xFu);
        const float q6 = static_cast<float>((w >> 24) & 0xFu);
        const float q7 = static_cast<float>((w >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_b) {
                const float4 x0 = smem_x[t][w_idx * 2][h_lane];
                const float4 x1 = smem_x[t][w_idx * 2 + 1][h_lane];
                a0[t] = __fmaf_rn(q0, x0.x, a0[t]);
                a1[t] = __fmaf_rn(q1, x0.y, a1[t]);
                a2[t] = __fmaf_rn(q2, x0.z, a2[t]);
                a3[t] = __fmaf_rn(q3, x0.w, a3[t]);
                a0[t] = __fmaf_rn(q4, x1.x, a0[t]);
                a1[t] = __fmaf_rn(q5, x1.y, a1[t]);
                a2[t] = __fmaf_rn(q6, x1.z, a2[t]);
                a3[t] = __fmaf_rn(q7, x1.w, a3[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_b) {
            const float dot_q = (a0[t] + a1[t]) + (a2[t] + a3[t]);
            const float sum_x = smem_x[t][8][h_lane].x;
            acc[t] = __fmaf_rn(dot_q, sc, __fmaf_rn(sum_x, bi, acc[t]));
        }
    }
}

// High-occupancy half-warp Q4 GEMM for `B = 5..9` verify (`22,032 B` SMEM -> `3-4 CTAs/SM`, `STACK: 0`).
// Grid: `(ceil(rows / 16), ceil(b_count / 9))`, Block: `256` (16 half-warps = 16 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 3) q38_q4_gemm_b9_hw(
    const uint4* __restrict__ w_u128,      // [rows, cols / 32]
    const uint32_t* __restrict__ sc_u32,   // [rows, cols / 64]
    const uint32_t* __restrict__ bi_u32,   // [rows, cols / 64]
    const float4* x4_batch,                // [b_count, cols / 4]
    float* y_batch,                        // [b_count, rows]
    int32_t rows,
    int32_t cols,
    int32_t b_count,
    int32_t post_mode) {
    __shared__ float4 smem_x[9][9][17];    // `22,032` B SMEM (`0` bank conflicts, `3-4 CTAs/SM`!)

    const int tid = threadIdx.x;           // 0..255
    const int hw_id = tid >> 4;            // 0..15 (row within CTA)
    const int h_lane = tid & 15;           // 0..15 (group within 16-group tile)
    const int row = blockIdx.x * 16 + hw_id;
    const int b_base = blockIdx.y * 9;
    const int n_b = ((b_count - b_base) < 9) ? (b_count - b_base) : 9;
    const int n_groups = cols >> 5;
    const int cols4 = cols >> 2;
    const int sc_stride_u32 = cols >> 6;

    pdl_wait();
    float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int half_blk = tid >> 7;         // 0 or 1 (2 tokens staged in parallel!)
    const int local_tid = tid & 127;       // 0..127
    for (int g_base = 0; g_base < n_groups; g_base += 16) {
        const int tile_groups = ((n_groups - g_base) < 16) ? (n_groups - g_base) : 16;
        for (int t = half_blk; t < n_b; t += 2) {
            const float4* src_t = x4_batch + static_cast<size_t>(b_base + t) * cols4 + g_base * 8;
            stage_x_groups_tk17(src_t, smem_x[t], tile_groups, local_tid);
        }
        __syncthreads();

        const int g = g_base + h_lane;
        if (g < n_groups && row < rows) {
            const uint4 pk = w_u128[static_cast<size_t>(row) * n_groups + g];
            const float sc = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row) * sc_stride_u32, g);
            const float bi = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row) * sc_stride_u32, g);
            accum_q4_group32_tk17_multi<9>(pk, sc, bi, smem_x, n_b, h_lane, acc);
        }
        __syncthreads();
    }

    if (row < rows) {
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            if (t < n_b) {
                float v = acc[t];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                if (h_lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(b_base + t) * rows + row] = v;
                }
            }
        }
    }
    pdl_trigger();
}

// Blackwell BF16 Tensor Core (`mma.sync.m16n8k16.f32.bf16.bf16.f32`) Q4 GEMM for `B = 3..9` Verify
// (Issues #403, #411): single-pass `grid_y = 1` across `1..9` verify rows (`0` duplicate DRAM weight
// reads at `B = 9` via register-resident 9th-token MMA), `64 B` 4-group coalesced `uint4` loads across
// `tid4 = 0..3` distributed via width-4 `__shfl_sync` (`100%` 32B DRAM sector utilization, `0`
// redundant loads), and 16-group (`512`-col) XOR-swizzled `s_x` staging (`4x` fewer barriers,
// `0` SMEM bank conflicts, `14,432 B` SMEM -> `4 CTAs/SM` with full `64 KiB` L1 cache!).
// Grid: `(ceil(rows / 32), ceil(b_count / 9))`, Block: `256`
extern "C" __global__ void __launch_bounds__(256, 2) q38_q4_gemm_b8_tc_bf16(
    const uint4* __restrict__ w_u128,      // [rows, cols / 32]
    const uint32_t* __restrict__ sc_u32,   // [rows, cols / 64]
    const uint32_t* __restrict__ bi_u32,   // [rows, cols / 64]
    const float4* x4_batch,                // [b_count, cols / 4]
    float* y_batch,                        // [b_count, rows]
    int32_t rows,
    int32_t cols,
    int32_t b_count,
    int32_t post_mode) {
    __shared__ uint16_t s_nib_bf16[16];    //     32 B exact BF16 LUT for 0..15
    __shared__ uint32_t s_x[16][16][16];   // 16,384 B XOR-swizzled packed bf16x2 [sub_g][tok][k2]
    __shared__ float s_xsum[16][16];       //  1,024 B FP32 sum_x[sub_g][tok]
    __shared__ float s_red[4][32][17];     //  8,704 B K-warp reduction (Total = 26,144 B -> 2 CTAs/SM in 64 KiB!)

    const int tid = threadIdx.x;           // 0..255
    if (tid < 16) {
        const uint64_t pack = (tid < 4) ? leansonic::verified::kQ38NibBf16Lo0_1481
            : (tid < 8) ? leansonic::verified::kQ38NibBf16Lo1_1481
            : (tid < 12) ? leansonic::verified::kQ38NibBf16Hi0_1481
            : leansonic::verified::kQ38NibBf16Hi1_1481;
        s_nib_bf16[tid] = static_cast<uint16_t>((pack >> ((tid & 3) * 16)) & 0xFFFFu);
    }

    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;             // 0..31
    const int m_warp = warp_id >> 2;       // 0..1 (16 rows each)
    const int k_warp = warp_id & 3;        // 0..3 (4 groups each = 16 groups / 512 cols per tile)
    const int gid = lane >> 2;             // 0..7
    const int tid4 = lane & 3;             // 0..3
    const int swz_g = ((gid >> 1) & 3) << 2;
    const int row_base = blockIdx.x * 32;
    const int row0 = row_base + m_warp * 16 + gid;
    const int row1 = row0 + 8;
    const int b_base = blockIdx.y * 16;
    const int n_b = ((b_count - b_base) < 16) ? (b_count - b_base) : 16;
    const int n_groups = cols >> 5;
    const int cols4 = cols >> 2;
    const int sc_stride_u32 = cols >> 6;

    const int half_blk = tid >> 7;         // 0..1 (warp-uniform: warps 0..3 -> 0, warps 4..7 -> 1)
    const int local_tid = tid & 127;       // 0..127
    const int st_g = local_tid >> 3;       // 0..15 group within 16-group tile
    const int st_v = local_tid & 7;        // 0..7 float4 within group

    pdl_wait();
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc8_0 = 0.0f, acc8_1 = 0.0f, acc8_2 = 0.0f, acc8_3 = 0.0f;

    auto nib2_bf16 = [&](uint32_t bv) __attribute__((always_inline)) -> uint32_t {
        return static_cast<uint32_t>(s_nib_bf16[bv & 0xFu])
             | (static_cast<uint32_t>(s_nib_bf16[(bv >> 4) & 0xFu]) << 16);
    };

    const int sh_nib = tid4 * 8;
    const int tok_lo = tid4 * 2;
    const int tok_hi = tok_lo + 1;
    const int tok8_lo = 8 + tok_lo;
    const int tok8_hi = 8 + tok_hi;
    const int tok8_g = 8 + gid;

    for (int g_tile = 0; g_tile < n_groups; g_tile += 16) {
        const bool st_valid = (g_tile + st_g) < n_groups;
        for (int t = half_blk; t < n_b; t += 2) {
            const int swz_t = ((t >> 1) & 3) << 2;
            const float4 v = st_valid
                ? x4_batch[static_cast<size_t>(b_base + t) * cols4 + (g_tile + st_g) * 8 + st_v]
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t p0, p1;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(v.y), "f"(v.x));
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(v.w), "f"(v.z));
            s_x[st_g][t][(st_v * 2) ^ swz_t]     = p0;
            s_x[st_g][t][(st_v * 2 + 1) ^ swz_t] = p1;
            float psum = (v.x + v.y) + (v.z + v.w);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            if (st_v == 0) s_xsum[st_g][t] = psum;
        }
        __syncthreads();

        const int sub_base = k_warp * 4;
        const int g4 = g_tile + sub_base;
        if (g4 < n_groups) {
            // 4 threads (`tid4 = 0..3`) cooperatively load 4 contiguous 16B Q4 groups (`64 B` = 100% sector utilization!)
            const int my_g = g4 + tid4;
            uint4 pk0_own = {0u, 0u, 0u, 0u};
            uint4 pk1_own = {0u, 0u, 0u, 0u};
            float sc0_own = 0.0f, bi0_own = 0.0f, sc1_own = 0.0f, bi1_own = 0.0f;
            if (my_g < n_groups) {
                if (row0 < rows) {
                    pk0_own = w_u128[static_cast<size_t>(row0) * n_groups + my_g];
                    sc0_own = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row0) * sc_stride_u32, my_g);
                    bi0_own = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row0) * sc_stride_u32, my_g);
                }
                if (row1 < rows) {
                    pk1_own = w_u128[static_cast<size_t>(row1) * n_groups + my_g];
                    sc1_own = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row1) * sc_stride_u32, my_g);
                    bi1_own = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row1) * sc_stride_u32, my_g);
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (g4 + s < n_groups) {
                    const int sub_g = sub_base + s;
                    const uint32_t p0x = __shfl_sync(0xFFFFFFFFu, pk0_own.x, s, 4);
                    const uint32_t p0y = __shfl_sync(0xFFFFFFFFu, pk0_own.y, s, 4);
                    const uint32_t p0z = __shfl_sync(0xFFFFFFFFu, pk0_own.z, s, 4);
                    const uint32_t p0w = __shfl_sync(0xFFFFFFFFu, pk0_own.w, s, 4);
                    const uint32_t p1x = __shfl_sync(0xFFFFFFFFu, pk1_own.x, s, 4);
                    const uint32_t p1y = __shfl_sync(0xFFFFFFFFu, pk1_own.y, s, 4);
                    const uint32_t p1z = __shfl_sync(0xFFFFFFFFu, pk1_own.z, s, 4);
                    const uint32_t p1w = __shfl_sync(0xFFFFFFFFu, pk1_own.w, s, 4);
                    const float sc0 = __shfl_sync(0xFFFFFFFFu, sc0_own, s, 4);
                    const float bi0 = __shfl_sync(0xFFFFFFFFu, bi0_own, s, 4);
                    const float sc1 = __shfl_sync(0xFFFFFFFFu, sc1_own, s, 4);
                    const float bi1 = __shfl_sync(0xFFFFFFFFu, bi1_own, s, 4);

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d8_0 = 0.0f, d8_1 = 0.0f, d8_2 = 0.0f, d8_3 = 0.0f;
                    {
                        const uint32_t a0 = nib2_bf16(p0x >> sh_nib);
                        const uint32_t a1 = nib2_bf16(p1x >> sh_nib);
                        const uint32_t a2 = nib2_bf16(p0y >> sh_nib);
                        const uint32_t a3 = nib2_bf16(p1y >> sh_nib);
                        const uint32_t b0 = (gid < n_b) ? s_x[sub_g][gid][tid4 ^ swz_g] : 0u;
                        const uint32_t b1 = (gid < n_b) ? s_x[sub_g][gid][(tid4 + 4) ^ swz_g] : 0u;
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                        if (n_b > 8) {
                            const uint32_t b8_0 = (tok8_g < n_b) ? s_x[sub_g][tok8_g][tid4 ^ swz_g] : 0u;
                            const uint32_t b8_1 = (tok8_g < n_b) ? s_x[sub_g][tok8_g][(tid4 + 4) ^ swz_g] : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                                : "=f"(d8_0), "=f"(d8_1), "=f"(d8_2), "=f"(d8_3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b8_0), "r"(b8_1),
                                  "f"(d8_0), "f"(d8_1), "f"(d8_2), "f"(d8_3));
                        }
                    }
                    {
                        const uint32_t a0 = nib2_bf16(p0z >> sh_nib);
                        const uint32_t a1 = nib2_bf16(p1z >> sh_nib);
                        const uint32_t a2 = nib2_bf16(p0w >> sh_nib);
                        const uint32_t a3 = nib2_bf16(p1w >> sh_nib);
                        const uint32_t b0 = (gid < n_b) ? s_x[sub_g][gid][(tid4 + 8) ^ swz_g] : 0u;
                        const uint32_t b1 = (gid < n_b) ? s_x[sub_g][gid][(tid4 + 12) ^ swz_g] : 0u;
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                            : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                        if (n_b > 8) {
                            const uint32_t b8_0 = (tok8_g < n_b) ? s_x[sub_g][tok8_g][(tid4 + 8) ^ swz_g] : 0u;
                            const uint32_t b8_1 = (tok8_g < n_b) ? s_x[sub_g][tok8_g][(tid4 + 12) ^ swz_g] : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                                : "=f"(d8_0), "=f"(d8_1), "=f"(d8_2), "=f"(d8_3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b8_0), "r"(b8_1),
                                  "f"(d8_0), "f"(d8_1), "f"(d8_2), "f"(d8_3));
                        }
                    }

                    const float sx0 = (tok_lo < n_b) ? s_xsum[sub_g][tok_lo] : 0.0f;
                    const float sx1 = (tok_hi < n_b) ? s_xsum[sub_g][tok_hi] : 0.0f;
                    acc0 = fmaf(d0, sc0, fmaf(bi0, sx0, acc0));
                    acc1 = fmaf(d1, sc0, fmaf(bi0, sx1, acc1));
                    acc2 = fmaf(d2, sc1, fmaf(bi1, sx0, acc2));
                    acc3 = fmaf(d3, sc1, fmaf(bi1, sx1, acc3));
                    if (n_b > 8) {
                        const float sx8_0 = (tok8_lo < n_b) ? s_xsum[sub_g][tok8_lo] : 0.0f;
                        const float sx8_1 = (tok8_hi < n_b) ? s_xsum[sub_g][tok8_hi] : 0.0f;
                        acc8_0 = fmaf(d8_0, sc0, fmaf(bi0, sx8_0, acc8_0));
                        acc8_1 = fmaf(d8_1, sc0, fmaf(bi0, sx8_1, acc8_1));
                        acc8_2 = fmaf(d8_2, sc1, fmaf(bi1, sx8_0, acc8_2));
                        acc8_3 = fmaf(d8_3, sc1, fmaf(bi1, sx8_1, acc8_3));
                    }
                }
            }
        }
        __syncthreads();
    }

    const int rl0 = m_warp * 16 + gid;
    s_red[k_warp][rl0][tok_lo]     = acc0;
    s_red[k_warp][rl0][tok_hi]     = acc1;
    s_red[k_warp][rl0 + 8][tok_lo] = acc2;
    s_red[k_warp][rl0 + 8][tok_hi] = acc3;
    if (n_b > 8) {
        s_red[k_warp][rl0][tok8_lo]     = acc8_0;
        s_red[k_warp][rl0][tok8_hi]     = acc8_1;
        s_red[k_warp][rl0 + 8][tok8_lo] = acc8_2;
        s_red[k_warp][rl0 + 8][tok8_hi] = acc8_3;
    }
    __syncthreads();

    const int total_out = 32 * n_b;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int out_rl = idx / n_b;
        const int out_t = idx - out_rl * n_b;
        const int out_row = row_base + out_rl;
        if (out_row < rows) {
            float v = (s_red[0][out_rl][out_t] + s_red[1][out_rl][out_t])
                    + (s_red[2][out_rl][out_t] + s_red[3][out_rl][out_t]);
            if (post_mode == 1) v = ptx_silu(v * 0.25f);
            else if (post_mode == 2) v = ptx_sigmoid(v);
            y_batch[static_cast<size_t>(b_base + out_t) * rows + out_row] = v;
        }
    }
    pdl_trigger();
}

// Layer 1 causal PLE inject across `b = 0..b_count-1` (`Grid (4, 1)`, `Block 256`)
extern "C" __global__ void q38_ple_inject_seq_b(
    float* hc_batch,                          // [b_count, 10240]
    const float* kv_batch,                    // [b_count, 12800] (`key [10240]` + `val [2560]`)
    const float* __restrict__ norm_key_w,     // [4, 2560]
    const float* __restrict__ norm_query_w,   // [4, 2560]
    const float* __restrict__ norm_conv_w,    // [4, 2560]
    const float4* __restrict__ conv_w4,       // [4, 2560]
    float* ple_hist9,                         // [9, 10240]
    const int32_t* pos0_ptr,
    int32_t b_count) {
    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float smem_c[8];
    __shared__ float smem_scalars[4];

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* nk_s = norm_key_w + s * kD;
    const float* nq_s = norm_query_w + s * kD;
    const float* nc_s = norm_conv_w + s * kD;
    const float4* cw_s = conv_w4 + s * kD;

    pdl_wait();
    const int pos0 = *pos0_ptr;

    for (int b = 0; b < b_count; ++b) {
        const int pos = pos0 + b;
        float* hc_s = hc_batch + static_cast<size_t>(b) * kHcD + s * kD;
        const float* kv_b = kv_batch + static_cast<size_t>(b) * (kHcD + kD);
        const float* kr_s = kv_b + s * kD;
        const float* val_raw = kv_b + kHcD;

        float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
        for (int d = tid; d < kD; d += 256) {
            float kv = kr_s[d];
            float qv = hc_s[d];
            float vv = val_raw[d];
            sq_k += kv * kv;
            sq_q += qv * qv;
            sq_v += vv * vv;
        }
        sq_k = warp_sum(sq_k);
        sq_q = warp_sum(sq_q);
        sq_v = warp_sum(sq_v);
        if (lane == 0) {
            smem_a[warp_id] = sq_k;
            smem_b[warp_id] = sq_q;
            smem_c[warp_id] = sq_v;
        }
        __syncthreads();
        if (warp_id == 0) {
            float tk = (lane < 8) ? smem_a[lane] : 0.0f;
            float tq = (lane < 8) ? smem_b[lane] : 0.0f;
            float tv = (lane < 8) ? smem_c[lane] : 0.0f;
            tk = warp_sum(tk);
            tq = warp_sum(tq);
            tv = warp_sum(tv);
            if (lane == 0) {
                smem_scalars[0] = ptx_rsqrt(tk * (1.0f / 2560.0f) + 1e-6f);
                smem_scalars[1] = ptx_rsqrt(tq * (1.0f / 2560.0f) + 1e-6f);
                smem_scalars[3] = tv * (1.0f / 2560.0f);
            }
        }
        __syncthreads();

        const float inv_k = smem_scalars[0];
        const float inv_q = smem_scalars[1];
        float dot = 0.0f;
        for (int d = tid; d < kD; d += 256) {
            dot += (kr_s[d] * inv_k * nk_s[d]) * (hc_s[d] * inv_q * nq_s[d]);
        }
        dot = warp_sum(dot);
        if (lane == 0) smem_a[warp_id] = dot;
        __syncthreads();
        if (warp_id == 0) {
            float td = (lane < 8) ? smem_a[lane] : 0.0f;
            td = warp_sum(td);
            if (lane == 0) {
                float g = td * 0.01976423537605237f;
                float g_abs = fabsf(g);
                float g_clamp = (g_abs < 1e-6f) ? 1e-6f : g_abs;
                float signed_sqrt = (g > 0.0f) ? ptx_sqrt(g_clamp) : ((g < 0.0f) ? -ptx_sqrt(g_clamp) : 0.0f);
                float sig = ptx_sigmoid(signed_sqrt);
                smem_scalars[2] = sig;
                smem_scalars[3] = ptx_rsqrt(sig * sig * smem_scalars[3] + 1e-6f);
            }
        }
        __syncthreads();

        const float sig_g = smem_scalars[2];
        const float inv_gv = smem_scalars[3];
        const int s_m9 = pos % 9;
        const int s_m6 = (pos + 3) % 9;
        const int s_m3 = (pos + 6) % 9;

        for (int d = tid; d < kD; d += 256) {
            const int ch = s * kD + d;
            float gv = sig_g * val_raw[d];
            float gvn = gv * inv_gv * nc_s[d];

            float x_m9 = ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch];
            float x_m6 = ple_hist9[static_cast<size_t>(s_m6) * kHcD + ch];
            float x_m3 = ple_hist9[static_cast<size_t>(s_m3) * kHcD + ch];
            ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch] = gvn;

            float4 cw = cw_s[d];
            float c_out = ptx_silu(cw.x * x_m9 + cw.y * x_m6 + cw.z * x_m3 + cw.w * gvn);
            hc_s[d] += gv + c_out;
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Grid: `(4, B)`, Block: `256`
extern "C" __global__ void q38_hc_norm4_batch(
    const float* hc_in_batch,             // [B, 10240]
    const float* __restrict__ hc_gamma,   // [4, 2560]
    float* hc_normed_batch) {             // [B, 10240]
    __shared__ float smem_sq[8];
    __shared__ float smem_inv;

    const int s = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float4* gam4 = reinterpret_cast<const float4*>(hc_gamma + s * kD);

    pdl_wait();
    const size_t off = static_cast<size_t>(b) * kHcD + s * kD;
    const float4* src4 = reinterpret_cast<const float4*>(hc_in_batch + off);
    float4* dst4 = reinterpret_cast<float4*>(hc_normed_batch + off);

    float4 r0 = src4[tid];
    float4 r1 = src4[tid + 256];
    float4 r2 = (tid < 128) ? src4[tid + 512] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float sq = (r0.x * r0.x + r0.y * r0.y) + (r0.z * r0.z + r0.w * r0.w)
             + (r1.x * r1.x + r1.y * r1.y) + (r1.z * r1.z + r1.w * r1.w)
             + (r2.x * r2.x + r2.y * r2.y) + (r2.z * r2.z + r2.w * r2.w);
    sq = warp_sum(sq);
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_sq[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem_inv = ptx_rsqrt(tot * (1.0f / 2560.0f) + 1e-6f);
    }
    __syncthreads();

    const float inv = smem_inv;
    {
        float4 g0 = gam4[tid];
        dst4[tid] = make_float4(r0.x * inv * g0.x, r0.y * inv * g0.y, r0.z * inv * g0.z, r0.w * inv * g0.w);
        float4 g1 = gam4[tid + 256];
        dst4[tid + 256] = make_float4(r1.x * inv * g1.x, r1.y * inv * g1.y, r1.z * inv * g1.z, r1.w * inv * g1.w);
        if (tid < 128) {
            float4 g2 = gam4[tid + 512];
            dst4[tid + 512] = make_float4(r2.x * inv * g2.x, r2.y * inv * g2.y, r2.z * inv * g2.z, r2.w * inv * g2.w);
        }
    }
    pdl_trigger();
}

// `0-ULP` Exact Batched `hc_down_inj_10k` (`1` warp/row = `8` rows/CTA, `4` tokens × `32`-group `K_TILE` = `16,896` B SMEM -> `3` CTAs/SM!)
// Accumulates `part_lo[t]` (`g < 160`) and `part_hi[t]` (`g >= 160`) separately so `warp_sum(part_lo) + warp_sum(part_hi)`
// matches `B = 1` (`q38_hc_down_inj_10k`) bit-for-bit (`0-ULP`)!
// Grid: `(41 or 40, ceil(b_count / 4))`, Block: `256`
extern "C" __global__ void q38_hc_down_inj_10k_b4(
    const uint4* __restrict__ down_w,     // [320, 320]
    const uint32_t* __restrict__ down_sc, // [320, 160]
    const uint32_t* __restrict__ down_bi, // [320, 160]
    const uint4* __restrict__ inj_w,      // [4, 320]
    const uint32_t* __restrict__ inj_sc,  // [4, 160]
    const uint32_t* __restrict__ inj_bi,  // [4, 160]
    const float4* hc_normed4_batch,       // [b_count, 2560]
    float* hc_low_batch,                  // [b_count, 320]
    float* hc_inj4_batch,                 // [b_count, 4]
    int32_t b_count,
    int32_t has_inject) {
    __shared__ float4 smem_x[4][9][33];   // `19,008` B SMEM -> `3` CTAs/SM, `0` bank conflicts!

    const int tid = threadIdx.x;          // 0..255 (`32 * 8 = 256` `float4`s!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int max_rows = has_inject ? 324 : 320;
    const int b_base = blockIdx.y * 4;
    const int n_b = ((b_count - b_base) < 4) ? (b_count - b_base) : 4;

    pdl_wait();
    float part_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float part_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* rw = nullptr;
    const uint32_t* rsc = nullptr;
    const uint32_t* rbi = nullptr;
    if (row < max_rows) {
        rw = (row < 320)
            ? (down_w + static_cast<size_t>(row) * 320u)
            : (inj_w + static_cast<size_t>(row - 320) * 320u);
        rsc = (row < 320)
            ? (down_sc + static_cast<size_t>(row) * 160u)
            : (inj_sc + static_cast<size_t>(row - 320) * 160u);
        rbi = (row < 320)
            ? (down_bi + static_cast<size_t>(row) * 160u)
            : (inj_bi + static_cast<size_t>(row - 320) * 160u);
    }

    for (int g_base = 0; g_base < 320; g_base += 32) {
        for (int t = 0; t < n_b; ++t) {
            const float4* src_t = hc_normed4_batch + static_cast<size_t>(b_base + t) * 2560u + g_base * 8;
            stage_x_groups_tk33(src_t, smem_x[t], 32, tid);
        }
        __syncthreads();

        if (row < max_rows) {
            const int g = g_base + lane;
            uint4 pk = rw[g];
            float sc = load_bf16_from_u32_array(rsc, g);
            float bi = load_bf16_from_u32_array(rbi, g);
            // The scalar kernel assigns alternating 32-group tiles to its two warps.
            if ((g_base / 32) % 2 == 0) {
                accum_q4_group32_tk33_multi<4>(pk, sc, bi, smem_x, n_b, lane, part_lo);
            } else {
                accum_q4_group32_tk33_multi<4>(pk, sc, bi, smem_x, n_b, lane, part_hi);
            }
        }
        __syncthreads();
    }

    if (row < max_rows) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_b) {
                float v = warp_sum(part_lo[t]) + warp_sum(part_hi[t]);
                if (lane == 0) {
                    if (row < 320) {
                        hc_low_batch[static_cast<size_t>(b_base + t) * 320u + row] = ptx_silu(v * 0.25f);
                    } else {
                        hc_inj4_batch[static_cast<size_t>(b_base + t) * 4u + (row - 320)] = v;
                    }
                }
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` Batched `hc_up_mix4` (`8` tokens/tile × `10` groups = `11,520` B SMEM -> `5` CTAs/SM!)
// Grid: `(320, ceil(b_count / 8))`, Block: `256`
extern "C" __global__ void q38_hc_up_mix4_b8(
    const uint4* __restrict__ up_w,       // [10240, 10]
    const uint32_t* __restrict__ up_sc,   // [10240, 5]
    const uint32_t* __restrict__ up_bi,   // [10240, 5]
    const float4* hc_low4_batch,          // [b_count, 80]
    const float* hc_normed_batch,         // [b_count, 10240]
    float* mixed_out_batch,               // [b_count, 2560]
    int32_t b_count) {
    __shared__ float4 smem_low9[8 * 10 * 9]; // `11,520` B SMEM -> `5` CTAs/SM!

    const int tid = threadIdx.x;
    const int b_base = blockIdx.y * 8;
    const int n_b = ((b_count - b_base) < 8) ? (b_count - b_base) : 8;

    pdl_wait();
    for (int t = 0; t < n_b; ++t) {
        stage_x_groups_smem9(hc_low4_batch + static_cast<size_t>(b_base + t) * 80u, smem_low9 + t * 10 * 9, 10, tid);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp_id;
    if (d < kD) {
        const int s = lane >> 3;
        const int sub_lane = lane & 7;
        const size_t row = static_cast<size_t>(s) * kD + static_cast<size_t>(d);
        const uint4* rw = up_w + row * 10u;
        const uint32_t* rsc = up_sc + row * 5u;
        const uint32_t* rbi = up_bi + row * 5u;

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int g0 = sub_lane;
            uint4 pk0 = rw[g0];
            float sc0 = load_bf16_from_u32_array(rsc, g0);
            float bi0 = load_bf16_from_u32_array(rbi, g0);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk0, sc0, bi0, smem_low9 + (t * 10 + g0) * 9);
                }
            }
        }
        if (sub_lane < 2) {
            const int g1 = 8 + sub_lane;
            uint4 pk1 = rw[g1];
            float sc1 = load_bf16_from_u32_array(rsc, g1);
            float bi1 = load_bf16_from_u32_array(rbi, g1);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk1, sc1, bi1, smem_low9 + (t * 10 + g1) * 9);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < n_b) {
                float a = acc[t];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                float weighted = 0.0f;
                if (sub_lane == 0) {
                    weighted = ptx_sigmoid(a) * hc_normed_batch[static_cast<size_t>(b_base + t) * kHcD + row];
                }
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 16);
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 8);
                if (lane == 0) {
                    mixed_out_batch[static_cast<size_t>(b_base + t) * kD + d] = weighted * 0.25f;
                }
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` Single-Wave Single-Pass `B <= 9` `hc_down_inj_10k_b9` (Issue #419):
// `Block = 256` (`8` warps = `8` rows/CTA, `2 CTAs/SM = 16 warps/SM` inside default `64 KiB` carveout!),
// `Grid = (41 or 40, ceil(b_count / 5))` (`82 <= 108` SMs = single wave at `B = 6..9`, vs `123` 2-wave CTAs in `b4`!).
// Static SMEM: `smem_x[5][9][33]` = `23,760 B` (`2 * (23,760 + 1,024) = 49,568 <= 65,536 B` -> full `64 KiB` L1 cache, `0` bank conflicts, `STACK: 0`)!
extern "C" __global__ void __launch_bounds__(256, 2) q38_hc_down_inj_10k_b9(
    const uint4* __restrict__ down_w,     // [320, 320]
    const uint32_t* __restrict__ down_sc, // [320, 160]
    const uint32_t* __restrict__ down_bi, // [320, 160]
    const uint4* __restrict__ inj_w,      // [4, 320]
    const uint32_t* __restrict__ inj_sc,  // [4, 160]
    const uint32_t* __restrict__ inj_bi,  // [4, 160]
    const float4* __restrict__ hc_normed4_batch, // [b_count, 2560]
    float* __restrict__ hc_low_batch,     // [b_count, 320]
    float* __restrict__ hc_inj4_batch,    // [b_count, 4]
    int32_t b_count,
    int32_t has_inject) {
    __shared__ float4 smem_x[5][9][33];   // `23,760 B` SMEM -> `2 CTAs/SM`, full `64 KiB` L1 cache, `0` bank conflicts!

    const int tid = threadIdx.x;          // 0..255
    const int warp_id = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int max_rows = has_inject ? 324 : 320;
    const int b_base = blockIdx.y * 5;
    const int n_b = ((b_count - b_base) < 5) ? (b_count - b_base) : 5;
    if (n_b <= 0) return;

    pdl_wait();
    float part_lo[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float part_hi[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint4* rw = nullptr;
    const uint32_t* rsc = nullptr;
    const uint32_t* rbi = nullptr;
    if (row < max_rows) {
        rw = (row < 320)
            ? (down_w + static_cast<size_t>(row) * 320u)
            : (inj_w + static_cast<size_t>(row - 320) * 320u);
        rsc = (row < 320)
            ? (down_sc + static_cast<size_t>(row) * 160u)
            : (inj_sc + static_cast<size_t>(row - 320) * 160u);
        rbi = (row < 320)
            ? (down_bi + static_cast<size_t>(row) * 160u)
            : (inj_bi + static_cast<size_t>(row - 320) * 160u);
    }

    for (int g_base = 0; g_base < 320; g_base += 32) {
        for (int t = 0; t < n_b; ++t) {
            const float4* src_t = hc_normed4_batch + static_cast<size_t>(b_base + t) * 2560u + g_base * 8;
            stage_x_groups_tk33(src_t, smem_x[t], 32, tid);
        }
        __syncthreads();

        if (row < max_rows) {
            const int g = g_base + lane;
            const uint4 pk = __ldg(rw + g);
            const float sc = load_bf16_from_u32_array(rsc, g);
            const float bi = load_bf16_from_u32_array(rbi, g);
            if ((g_base / 32) % 2 == 0) {
                accum_q4_group32_tk33_multi<5>(pk, sc, bi, smem_x, n_b, lane, part_lo);
            } else {
                accum_q4_group32_tk33_multi<5>(pk, sc, bi, smem_x, n_b, lane, part_hi);
            }
        }
        __syncthreads();
    }

    if (row < max_rows) {
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            if (t < n_b) {
                const float v = warp_sum(part_lo[t]) + warp_sum(part_hi[t]);
                if (lane == 0) {
                    if (row < 320) {
                        hc_low_batch[static_cast<size_t>(b_base + t) * 320u + row] = ptx_silu(v * 0.25f);
                    } else {
                        hc_inj4_batch[static_cast<size_t>(b_base + t) * 4u + (row - 320)] = v;
                    }
                }
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` Single-Pass `B <= 9` Batched `hc_up_mix4_b9` (#411):
// `9` tokens/tile × `10` groups × `9` `float4` = `12,960 B <= 16 KiB` SMEM (`4 CTAs/SM`,
// full `64 KiB` L1 preserved, `2x` fewer `up_w` DRAM reads at `B = 9` vs `b8`, `0-ULP` bit-exact!).
// Grid: `(320, ceil(b_count / 9))`, Block: `256`
extern "C" __global__ void q38_hc_up_mix4_b9(
    const uint4* __restrict__ up_w,       // [10240, 10]
    const uint32_t* __restrict__ up_sc,   // [10240, 5]
    const uint32_t* __restrict__ up_bi,   // [10240, 5]
    const float4* __restrict__ hc_low4_batch,   // [b_count, 80]
    const float* __restrict__ hc_normed_batch,  // [b_count, 10240]
    float* __restrict__ mixed_out_batch,        // [b_count, 2560]
    int32_t b_count) {
    __shared__ float4 smem_low9[9 * 10 * 9]; // 12,960 B SMEM (<= 16 KiB -> 4 CTAs/SM!)

    const int tid = threadIdx.x;
    const int b_base = blockIdx.y * 9;
    const int n_b = ((b_count - b_base) < 9) ? (b_count - b_base) : 9;

    pdl_wait();
    for (int t = 0; t < n_b; ++t) {
        stage_x_groups_smem9(hc_low4_batch + static_cast<size_t>(b_base + t) * 80u, smem_low9 + t * 10 * 9, 10, tid);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp_id;
    if (d < kD) {
        const int s = lane >> 3;
        const int sub_lane = lane & 7;
        const size_t row = static_cast<size_t>(s) * kD + static_cast<size_t>(d);
        const uint4* rw = up_w + row * 10u;
        const uint32_t* rsc = up_sc + row * 5u;
        const uint32_t* rbi = up_bi + row * 5u;

        float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int g0 = sub_lane;
            const uint4 pk0 = __ldg(rw + g0);
            const float sc0 = load_bf16_from_u32_array(rsc, g0);
            const float bi0 = load_bf16_from_u32_array(rbi, g0);
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk0, sc0, bi0, smem_low9 + (t * 10 + g0) * 9);
                }
            }
        }
        if (sub_lane < 2) {
            const int g1 = 8 + sub_lane;
            const uint4 pk1 = __ldg(rw + g1);
            const float sc1 = load_bf16_from_u32_array(rsc, g1);
            const float bi1 = load_bf16_from_u32_array(rbi, g1);
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk1, sc1, bi1, smem_low9 + (t * 10 + g1) * 9);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            if (t < n_b) {
                float a = acc[t];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
                float weighted = 0.0f;
                if (sub_lane == 0) {
                    weighted = ptx_sigmoid(a) * hc_normed_batch[static_cast<size_t>(b_base + t) * kHcD + row];
                }
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 16);
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 8);
                if (lane == 0) {
                    mixed_out_batch[static_cast<size_t>(b_base + t) * kD + d] = weighted * 0.25f;
                }
            }
        }
    }
    pdl_trigger();
}

// Grid: `(3, B)`, Block: `256`
extern "C" __global__ void q38_hc_inject4_vec_batch(
    float4* hc_inout4_batch,              // [B, 4, 640]
    const float4* branch_out4_batch,      // [B, 640]
    const float4* inj_raw4_batch) {       // [B]
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int b_idx = blockIdx.y;
    pdl_wait();
    if (d4 < 640) {
        const float4 raw = inj_raw4_batch[b_idx];
        const float w0 = 2.0f * ptx_sigmoid(raw.x * 0.25f);
        const float w1 = 2.0f * ptx_sigmoid(raw.y * 0.25f);
        const float w2 = 2.0f * ptx_sigmoid(raw.z * 0.25f);
        const float w3 = 2.0f * ptx_sigmoid(raw.w * 0.25f);
        const float4 b = branch_out4_batch[static_cast<size_t>(b_idx) * 640u + d4];
        float4* hc = hc_inout4_batch + static_cast<size_t>(b_idx) * 2560u;

        float4 h0 = hc[d4];
        hc[d4] = make_float4(h0.x + b.x * w0, h0.y + b.y * w0, h0.z + b.z * w0, h0.w + b.w * w0);
        float4 h1 = hc[640 + d4];
        hc[640 + d4] = make_float4(h1.x + b.x * w1, h1.y + b.y * w1, h1.z + b.z * w1, h1.w + b.w * w1);
        float4 h2 = hc[1280 + d4];
        hc[1280 + d4] = make_float4(h2.x + b.x * w2, h2.y + b.y * w2, h2.z + b.z * w2, h2.w + b.w * w2);
        float4 h3 = hc[1920 + d4];
        hc[1920 + d4] = make_float4(h3.x + b.x * w3, h3.y + b.y * w3, h3.z + b.z * w3, h3.w + b.w * w3);
    }
    pdl_trigger();
}

// Fused `0-ULP` `q38_hc_inject4_vec_batch` + next sub-layer `q38_hc_norm4_batch` (Issue #403).
// Eliminates 95 kernel launches and ~31 MB of DRAM round-trips per decode/verify step!
// Grid: `(4, B)`, Block: `256` (`0-ULP` bitwise identical to separate inject4 + norm4!)
extern "C" __global__ void q38_hc_inject4_norm4_batch(
    float4* hc_inout4_batch,              // [B, 4, 640]
    const float4* branch_out4_batch,      // [B, 640]
    const float* inj_raw_batch,           // [B, 4]
    const float4* __restrict__ next_gam4, // [4, 640]
    float4* hc_normed4_batch) {           // [B, 4, 640]
    __shared__ float smem_sq[8];
    __shared__ float smem_inv;

    const int s = blockIdx.x;             // 0..3
    const int b_idx = blockIdx.y;
    const int tid = threadIdx.x;          // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const float ws = 2.0f * ptx_sigmoid(inj_raw_batch[static_cast<size_t>(b_idx) * 4u + s] * 0.25f);
    const float4* br4 = branch_out4_batch + static_cast<size_t>(b_idx) * 640u;
    const size_t off4 = static_cast<size_t>(b_idx) * 2560u + static_cast<size_t>(s) * 640u;
    float4* hc4 = hc_inout4_batch + off4;
    float4* dst4 = hc_normed4_batch + off4;
    const float4* gam4 = next_gam4 + static_cast<size_t>(s) * 640u;

    float4 h0 = hc4[tid];
    float4 b0 = br4[tid];
    float4 r0 = make_float4(h0.x + b0.x * ws, h0.y + b0.y * ws, h0.z + b0.z * ws, h0.w + b0.w * ws);
    hc4[tid] = r0;

    float4 h1 = hc4[tid + 256];
    float4 b1 = br4[tid + 256];
    float4 r1 = make_float4(h1.x + b1.x * ws, h1.y + b1.y * ws, h1.z + b1.z * ws, h1.w + b1.w * ws);
    hc4[tid + 256] = r1;

    float4 r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128) {
        float4 h2 = hc4[tid + 512];
        float4 b2 = br4[tid + 512];
        r2 = make_float4(h2.x + b2.x * ws, h2.y + b2.y * ws, h2.z + b2.z * ws, h2.w + b2.w * ws);
        hc4[tid + 512] = r2;
    }

    float sq = (r0.x * r0.x + r0.y * r0.y) + (r0.z * r0.z + r0.w * r0.w)
             + (r1.x * r1.x + r1.y * r1.y) + (r1.z * r1.z + r1.w * r1.w)
             + (r2.x * r2.x + r2.y * r2.y) + (r2.z * r2.z + r2.w * r2.w);
    sq = warp_sum(sq);
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_sq[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem_inv = ptx_rsqrt(tot * (1.0f / 2560.0f) + 1e-6f);
    }
    __syncthreads();

    const float inv = smem_inv;
    {
        float4 g0 = gam4[tid];
        dst4[tid] = make_float4(r0.x * inv * g0.x, r0.y * inv * g0.y, r0.z * inv * g0.z, r0.w * inv * g0.w);
        float4 g1 = gam4[tid + 256];
        dst4[tid + 256] = make_float4(r1.x * inv * g1.x, r1.y * inv * g1.y, r1.z * inv * g1.z, r1.w * inv * g1.w);
        if (tid < 128) {
            float4 g2 = gam4[tid + 512];
            dst4[tid + 512] = make_float4(r2.x * inv * g2.x, r2.y * inv * g2.y, r2.z * inv * g2.z, r2.w * inv * g2.w);
        }
    }
    pdl_trigger();
}

// Causal Conv4 + SiLU over `b = 0..b_count-1` (`Grid (40, 1)`, `Block 256`, `gdn_in` stride = `16,480`)
extern "C" __global__ void q38_gdn_conv_silu_seq_b(
    const float* gdn_in_batch,            // [b_count, 16480] (first `10240` = QKV)
    const float4* __restrict__ conv_w4,   // [10240]
    float* conv_hist3,                    // [10240 * 3]
    float* qkv_conv_batch,                // [b_count, 10240]
    int32_t b_count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    float4 w = (c < 10240) ? conv_w4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    if (c < 10240) {
        float* h = conv_hist3 + c * 3;
        float h0 = h[0], h1 = h[1], h2 = h[2];
        for (int b = 0; b < b_count; ++b) {
            float x = gdn_in_batch[static_cast<size_t>(b) * 16480u + c];
            float y = ptx_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
            qkv_conv_batch[static_cast<size_t>(b) * 10240u + c] = y;
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    pdl_trigger();
}

// `0-ULP` On-Chip Causal GDN Recurrent Step across `b = 0..b_count-1` (`Grid (48, 1)`, `Block 128`)
// Keeps `S_vh[0..63][dv]` in conflict-free `smem_S[64][129]` (`33,024 B`) and `S_vh[64..127][dv]` in registers (`s_hi[64]`),
// eliminating `98%` (`576 MiB -> 6 MiB`/layer) of global state traffic while preserving exact `0-ULP` `dk = 0..127` order!
extern "C" __global__ void q38_gdn_recurrent_step_seq_b(
    const float* qkv_conv_batch,          // [b_count, 10240]
    const float* gdn_in_batch,            // [b_count, 16480] (`+10240` = `Z[6144], B[48], A[48]`)
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count,
    float* state_f32,                     // [48 * 128 * 128]
    float* gdn_out_batch) {               // [b_count, 6144]
    __shared__ float smem_S[64][129];     // `33,024` B SMEM (`0` bank conflicts: stride `129` is odd!)
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_red[4];
    __shared__ float smem_gate[3];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int dv = threadIdx.x;
    const int warp_id = dv >> 5;
    const int lane = dv & 31;
    const float nw_dv = norm_w[dv];
    const float al_vh = (dv == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (dv == 0) ? dt_bias[vh] : 0.0f;
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    pdl_wait();
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        smem_S[dk][dv] = S_vh[dk * 128 + dv];
    }
    float s_hi[64];
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        s_hi[dk] = S_vh[(64 + dk) * 128 + dv];
    }
    __syncthreads();

    for (int b = 0; b < b_count; ++b) {
        const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(b) * 10240u;
        const float* zba_buf = gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u;

        float qv = qkv_conv[kh * 128 + dv];
        float kv = qkv_conv[2048 + kh * 128 + dv];
        float q_sq = warp_sum(qv * qv);
        float k_sq = warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = q_sq;
        __syncthreads();
        float q_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float q_inv = ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
        __syncthreads();
        if (lane == 0) smem_red[warp_id] = k_sq;
        __syncthreads();
        float k_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float k_inv = ptx_rsqrt(k_tot + 1e-6f);

        smem_q[dv] = qv * q_inv;
        smem_k[dv] = kv * k_inv;
        if (dv == 0) {
            float b_raw = zba_buf[6144 + vh];
            float a_raw = zba_buf[6192 + vh];
            float g = -ptx_exp(al_vh) * ptx_softplus(a_raw + dt_vh);
            smem_gate[0] = ptx_exp(g);
            smem_gate[1] = ptx_sigmoid(b_raw);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            kv_mem += (smem_S[dk][dv] * decay) * smem_k[dk];
        }
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            kv_mem += (s_hi[dk] * decay) * smem_k[64 + dk];
        }
        const float v_val = qkv_conv[4096 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        float out_v = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            float s_new = gdn_update_value(smem_S[dk][dv], decay, smem_k[dk], delta);
            smem_S[dk][dv] = s_new;
            out_v += s_new * smem_q[dk];
        }
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            float s_new = gdn_update_value(s_hi[dk], decay, smem_k[64 + dk], delta);
            s_hi[dk] = s_new;
            out_v += s_new * smem_q[64 + dk];
        }

        float o_sq = warp_sum(out_v * out_v);
        if (lane == 0) smem_red[warp_id] = o_sq;
        __syncthreads();
        if (dv == 0) {
            float o_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            smem_gate[2] = ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();

        float z_val = zba_buf[vh * 128 + dv];
        float gate_act = use_sigmoid_gate ? ptx_sigmoid(z_val) : ptx_silu(z_val);
        gdn_out_batch[static_cast<size_t>(b) * 6144u + vh * 128 + dv] = out_v * smem_gate[2] * nw_dv * gate_act;
        __syncthreads();
    }

    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        S_vh[dk * 128 + dv] = smem_S[dk][dv];
    }
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        S_vh[(64 + dk) * 128 + dv] = s_hi[dk];
    }
    pdl_trigger();
}

// Batched QSA Prep (`Grid (31, B)`, `Block 256` — writes `q_rot`, `q_gate`, `k_cache`, `v_cache`, `idx_q`, `idx_raw_k`)
extern "C" __global__ void q38_qsa_prep_batch(
    const float* qsa_proj_batch,               // [B, 13952]
    const float* __restrict__ q_norm_w,        // [256]
    const float* __restrict__ k_norm_w,        // [256]
    const float* __restrict__ idx_q_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* pos0_ptr,
    float* q_rot_batch,                        // [B, 24, 256]
    float* q_gate_batch,                       // [B, 24, 256]
    uint16_t* k_cache_fp16,                    // [max_ctx, 512]
    uint16_t* v_cache_fp16,                    // [max_ctx, 512]
    float* idx_q_batch,                        // [B, 4, 128]
    float* idx_raw_k_cache) {                  // [max_ctx, 128]
    __shared__ float smem_vec[256];
    __shared__ float smem_red[8];

    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos0_ptr + b;
    const float* qsa_proj = qsa_proj_batch + static_cast<size_t>(b) * 13952u;

    if (blk < 24) {
        const int h = blk;
        const float* src = qsa_proj + h * 512;
        q_gate_batch[static_cast<size_t>(b) * 6144u + h * 256 + tid] = src[256 + tid];
        float v = src[tid];
        float sq = warp_sum(v * v);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) smem_red[0] = ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = v * smem_red[0] * q_norm_w[tid];
        __syncthreads();

        float out_v = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_v = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        q_rot_batch[static_cast<size_t>(b) * 6144u + h * 256 + tid] = out_v;
    } else if (blk < 26) {
        const int kh = blk - 24;
        const float kv = qsa_proj[12288 + kh * 256 + tid];
        const float vv = qsa_proj[12800 + kh * 256 + tid];
        v_cache_fp16[static_cast<size_t>(pos) * 512u + kh * 256 + tid] = f32_to_fp16_bits(vv);

        float sq = warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane < 8) ? smem_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) smem_red[0] = ptx_rsqrt(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();
        smem_vec[tid] = kv * smem_red[0] * k_norm_w[tid];
        __syncthreads();

        float out_k = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
            out_k = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        k_cache_fp16[static_cast<size_t>(pos) * 512u + kh * 256 + tid] = f32_to_fp16_bits(out_k);
    } else if (blk < 30) {
        const int ih = blk - 26;
        float qv = 0.0f;
        if (tid < 128) {
            qv = qsa_proj[13312 + ih * 128 + tid];
            float sq = warp_sum(qv * qv);
            if (lane == 0) smem_red[warp_id] = sq;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv = ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
            smem_vec[tid] = qv * inv * idx_q_norm_w[tid];
        }
        __syncthreads();
        if (tid < 128) {
            float out_q = smem_vec[tid];
            if (tid < 64) {
                int f_idx = tid & 31;
                float s, c;
                ptx_sincos_rope(pos, inv_freq32[f_idx], &s, &c);
                out_q = (tid < 32)
                    ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                    : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
            }
            idx_q_batch[static_cast<size_t>(b) * 512u + ih * 128 + tid] = out_q;
        }
    } else {
        if (tid < 128) {
            idx_raw_k_cache[static_cast<size_t>(pos) * 128u + tid] = qsa_proj[13824 + tid];
        }
    }
    pdl_trigger();
}

// Race-free 4-token Indexer Block Pooling (`Grid (B, 1)`, `Block 128` — runs right after `q38_qsa_prep_batch`!)
extern "C" __global__ void q38_qsa_build_blocks_batch(
    const float* idx_raw_k_cache,              // [max_ctx, 128]
    const float* __restrict__ idx_k_norm_w,    // [128]
    const float* __restrict__ inv_freq32,      // [32]
    const int32_t* pos0_ptr,
    float* idx_block_k_cache) {                // [max_ctx / 4, 128]
    __shared__ float smem_vec[128];
    __shared__ float smem_red[4];

    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos0_ptr + b;
    if ((pos & 3) == 3) {
        const int b_idx = pos >> 2;
        const int g_start = pos - 3;
        float pooled = 0.25f * (
            idx_raw_k_cache[static_cast<size_t>(g_start) * 128u + tid] +
            idx_raw_k_cache[static_cast<size_t>(g_start + 1) * 128u + tid] +
            idx_raw_k_cache[static_cast<size_t>(g_start + 2) * 128u + tid] +
            idx_raw_k_cache[static_cast<size_t>(g_start + 3) * 128u + tid]);
        float sq = warp_sum(pooled * pooled);
        if (lane == 0) smem_red[warp_id] = sq;
        __syncthreads();
        float tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float inv = ptx_rsqrt(tot * (1.0f / 128.0f) + 1e-6f);
        smem_vec[tid] = pooled * inv * idx_k_norm_w[tid];
        __syncthreads();

        float out_bk = smem_vec[tid];
        if (tid < 64) {
            int f_idx = tid & 31;
            float s, c;
            ptx_sincos_rope(g_start, inv_freq32[f_idx], &s, &c);
            out_bk = (tid < 32)
                ? (smem_vec[tid] * c - smem_vec[tid + 32] * s)
                : (smem_vec[tid - 32] * s + smem_vec[tid] * c);
        }
        idx_block_k_cache[static_cast<size_t>(b_idx) * 128u + tid] = out_bk;
    }
    pdl_trigger();
}

// Long-context Batched QSA Block Scorer (`Grid (ceil(max_blocks / 8), B)`, `Block 256`)
extern "C" __global__ void q38_qsa_score_blocks_batch(
    const float4* idx_q4_batch,                 // [B, 4, 32]
    const float4* block_k4_cache,               // [max_blocks, 32]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    float* block_scores_batch) {                // [B, mask_stride]
    __shared__ float4 smem_q4[4][33];

    const int tid = threadIdx.x;
    const int b_tok = blockIdx.y;
    pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    if (n_blocks > 512) {
        if (tid < 128) {
            smem_q4[tid >> 5][tid & 31] = idx_q4_batch[static_cast<size_t>(b_tok) * 128u + tid];
        }
        __syncthreads();

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int blk = blockIdx.x * 8 + warp_id;
        if (blk < n_blocks) {
            float4 bk = block_k4_cache[static_cast<size_t>(blk) * 32u + lane];
            float s_tot = 0.0f;
            #pragma unroll
            for (int ih = 0; ih < 4; ++ih) {
                float4 qv = smem_q4[ih][lane];
                float d = warp_sum(qv.x * bk.x + qv.y * bk.y + qv.z * bk.z + qv.w * bk.w);
                if (d > 0.0f) s_tot += d;
            }
            if (lane == 0) {
                block_scores_batch[static_cast<size_t>(b_tok) * mask_stride + blk] = s_tot * 0.08838834764831845f;
            }
        }
    }
    pdl_trigger();
}

// Long-context Batched QSA Top-512 Selector (`Grid (1, B)`, `Block 256`)
extern "C" __global__ void q38_qsa_select_top512_batch(
    float* scores_batch,                        // [B, mask_stride]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    int32_t* block_mask_batch) {                // [B, mask_stride]
    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int b_tok = blockIdx.y;

    pdl_wait();
    const int n_blocks = (*pos0_ptr + b_tok + 1) >> 2;
    if (n_blocks > 512) {
        float* scores_scratch = scores_batch + static_cast<size_t>(b_tok) * mask_stride;
        int32_t* block_mask = block_mask_batch + static_cast<size_t>(b_tok) * mask_stride;
        for (int i = tid; i < n_blocks; i += 256) {
            block_mask[i] = 0;
        }
        __syncthreads();

        for (int sel = 0; sel < 512; ++sel) {
            float best_v = -1e30f;
            int best_i = 0;
            for (int i = tid; i < n_blocks; i += 256) {
                float v = scores_scratch[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                smem_val[warp_id] = best_v;
                smem_idx[warp_id] = best_i;
            }
            __syncthreads();
            if (tid == 0) {
                float fv = smem_val[0];
                int fi = smem_idx[0];
                for (int w = 1; w < 8; ++w) {
                    if (smem_val[w] > fv || (smem_val[w] == fv && smem_idx[w] < fi)) {
                        fv = smem_val[w];
                        fi = smem_idx[w];
                    }
                }
                block_mask[fi] = 1;
                scores_scratch[fi] = -1e30f;
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

// Batched Split-KV QSA GQA (`Grid (24, B)`, `Block 256`)
extern "C" __global__ void q38_qsa_attn_batch(
    const float* q_rot_batch,                   // [B, 24, 256]
    const float* q_gate_batch,                  // [B, 24, 256]
    const uint4* k_cache_u128,                  // [max_ctx, 2, 32]
    const uint4* v_cache_u128,                  // [max_ctx, 2, 32]
    const int32_t* block_mask_batch,            // [B, mask_stride]
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    float* attn_out_batch) {                    // [B, 24, 256]
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const int h = blockIdx.x;
    const int b_tok = blockIdx.y;
    const int kvh = h / 12;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos0_ptr + b_tok;
    const int n = pos + 1;
    const int complete_toks = (n >> 2) << 2;
    const int use_mask = ((n >> 2) > 512) ? 1 : 0;
    const int32_t* block_mask = block_mask_batch + static_cast<size_t>(b_tok) * mask_stride;

    const float* qh = q_rot_batch + static_cast<size_t>(b_tok) * 6144u + h * 256 + lane * 8;
    const float scale = 0.0625f;
    const float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
    const float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int j = warp_id; j < n; j += 8) {
        if (use_mask && j < complete_toks && block_mask[j >> 2] == 0) {
            continue;
        }
        const size_t kv_off = (static_cast<size_t>(j) * 2u + kvh) * 32u + lane;
        uint4 kp = k_cache_u128[kv_off];
        float dot = q0 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x & 0xFFFFu))
                  + q1 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x >> 16))
                  + q2 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y & 0xFFFFu))
                  + q3 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y >> 16))
                  + q4 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z & 0xFFFFu))
                  + q5 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z >> 16))
                  + q6 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w & 0xFFFFu))
                  + q7 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w >> 16));
        dot = warp_sum(dot);

        float m_new = (dot > m_w) ? dot : m_w;
        float alpha = (l_w == 0.0f) ? 0.0f : ptx_exp(m_w - m_new);
        float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        uint4 vp = v_cache_u128[kv_off];
        o0 = o0 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
        o1 = o1 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
        o2 = o2 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
        o3 = o3 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
        o4 = o4 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
        o5 = o5 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
        o6 = o6 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
        o7 = o7 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    const int base_d = lane * 8;
    smem_o[warp_id][base_d + 0] = o0;
    smem_o[warp_id][base_d + 1] = o1;
    smem_o[warp_id][base_d + 2] = o2;
    smem_o[warp_id][base_d + 3] = o3;
    smem_o[warp_id][base_d + 4] = o4;
    smem_o[warp_id][base_d + 5] = o5;
    smem_o[warp_id][base_d + 6] = o6;
    smem_o[warp_id][base_d + 7] = o7;
    __syncthreads();

    float m_max = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (smem_m[w] > m_max) m_max = smem_m[w];
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
        denom += smem_l[w] * s;
        sum_d += smem_o[w][tid] * s;
    }
    float g = ptx_sigmoid(q_gate_batch[static_cast<size_t>(b_tok) * 6144u + h * 256 + tid]);
    attn_out_batch[static_cast<size_t>(b_tok) * 6144u + h * 256 + tid] = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    pdl_trigger();
}

// Issue #1347: 4-step KV prefetch unrolling (`u4`, `0-ULP` exact order, `<= 64 regs / 0 spills`) for `q38_qsa_attn_batch`.
extern "C" __global__ void __launch_bounds__(256, 4) q38_qsa_attn_batch_u4(
    const float* q_rot_batch,
    const float* q_gate_batch,
    const uint4* k_cache_u128,
    const uint4* v_cache_u128,
    const int32_t* block_mask_batch,
    const int32_t* pos0_ptr,
    int32_t mask_stride,
    float* attn_out_batch) {
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const int h = blockIdx.x;
    const int b_tok = blockIdx.y;
    const int kvh = h / 12;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int pos = *pos0_ptr + b_tok;
    const int n = pos + 1;
    const int complete_toks = (n >> 2) << 2;
    const int use_mask = ((n >> 2) > 512) ? 1 : 0;
    const int32_t* block_mask = block_mask_batch + static_cast<size_t>(b_tok) * mask_stride;

    const float* qh = q_rot_batch + static_cast<size_t>(b_tok) * 6144u + h * 256 + lane * 8;
    const float scale = 0.0625f;
    const float q0 = qh[0] * scale, q1 = qh[1] * scale, q2 = qh[2] * scale, q3 = qh[3] * scale;
    const float q4 = qh[4] * scale, q5 = qh[5] * scale, q6 = qh[6] * scale, q7 = qh[7] * scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    auto step_kv = [&](const uint4 kp, size_t off) {
        float dot = q0 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x & 0xFFFFu))
                  + q1 * fp16_bits_to_f32(static_cast<uint16_t>(kp.x >> 16))
                  + q2 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y & 0xFFFFu))
                  + q3 * fp16_bits_to_f32(static_cast<uint16_t>(kp.y >> 16))
                  + q4 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z & 0xFFFFu))
                  + q5 * fp16_bits_to_f32(static_cast<uint16_t>(kp.z >> 16))
                  + q6 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w & 0xFFFFu))
                  + q7 * fp16_bits_to_f32(static_cast<uint16_t>(kp.w >> 16));
        dot = warp_sum(dot);
        float m_new = (dot > m_w) ? dot : m_w;
        float alpha = (l_w == 0.0f) ? 0.0f : ptx_exp(m_w - m_new);
        float p = ptx_exp(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        uint4 vp = v_cache_u128[off];
        o0 = o0 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x & 0xFFFFu));
        o1 = o1 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.x >> 16));
        o2 = o2 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y & 0xFFFFu));
        o3 = o3 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.y >> 16));
        o4 = o4 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z & 0xFFFFu));
        o5 = o5 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.z >> 16));
        o6 = o6 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w & 0xFFFFu));
        o7 = o7 * alpha + p * fp16_bits_to_f32(static_cast<uint16_t>(vp.w >> 16));
    };

    int j = warp_id;
    while (j < n) {
        size_t off0 = 0, off1 = 0, off2 = 0, off3 = 0;
        int cnt = 0;
        while (j < n && cnt < 4) {
            if (!(use_mask && j < complete_toks && block_mask[j >> 2] == 0)) {
                size_t o = (static_cast<size_t>(j) * 2u + kvh) * 32u + lane;
                if (cnt == 0) off0 = o;
                else if (cnt == 1) off1 = o;
                else if (cnt == 2) off2 = o;
                else off3 = o;
                ++cnt;
            }
            j += 8;
        }
        if (cnt == 0) break;
        uint4 kp0 = k_cache_u128[off0];
        uint4 kp1 = (cnt > 1) ? k_cache_u128[off1] : kp0;
        uint4 kp2 = (cnt > 2) ? k_cache_u128[off2] : kp0;
        uint4 kp3 = (cnt > 3) ? k_cache_u128[off3] : kp0;
        step_kv(kp0, off0);
        if (cnt > 1) step_kv(kp1, off1);
        if (cnt > 2) step_kv(kp2, off2);
        if (cnt > 3) step_kv(kp3, off3);
    }

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    const int base_d = lane * 8;
    smem_o[warp_id][base_d + 0] = o0;
    smem_o[warp_id][base_d + 1] = o1;
    smem_o[warp_id][base_d + 2] = o2;
    smem_o[warp_id][base_d + 3] = o3;
    smem_o[warp_id][base_d + 4] = o4;
    smem_o[warp_id][base_d + 5] = o5;
    smem_o[warp_id][base_d + 6] = o6;
    smem_o[warp_id][base_d + 7] = o7;
    __syncthreads();

    float m_max = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (smem_m[w] > m_max) m_max = smem_m[w];
    }
    float denom = 0.0f;
    float sum_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
        denom += smem_l[w] * s;
        sum_d += smem_o[w][tid] * s;
    }
    float g = ptx_sigmoid(q_gate_batch[static_cast<size_t>(b_tok) * 6144u + h * 256 + tid]);
    attn_out_batch[static_cast<size_t>(b_tok) * 6144u + h * 256 + tid] = (sum_d * ptx_rcp(fmaxf(denom, 1e-20f))) * g;
    pdl_trigger();
}

// `0-ULP` Batched BF16 Router (`4` tokens/tile × `80` groups = `46,080` B SMEM!)
// Grid: `(64, ceil(b_count / 4))`, Block: `256`
extern "C" __global__ void q38_bf16_router_512_b4(
    const uint4* __restrict__ w_bf16_u128, // [512, 320]
    const float4* x4_batch,                // [b_count, 640]
    float* logits512_batch,                // [b_count, 512]
    int32_t b_count) {
    __shared__ float4 smem_x9[4 * 80 * 9]; // `46,080` B SMEM
    const int tid = threadIdx.x;
    const int b_base = blockIdx.y * 4;
    const int n_b = ((b_count - b_base) < 4) ? (b_count - b_base) : 4;

    pdl_wait();
    for (int t = 0; t < n_b; ++t) {
        const float4* src = x4_batch + static_cast<size_t>(b_base + t) * 640u;
        float4* dst = smem_x9 + t * 80 * 9;
        for (int i = tid; i < 640; i += 256) {
            dst[(i >> 3) * 9 + (i & 7)] = src[i];
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row < kExp) {
        const uint4* w_row = w_bf16_u128 + static_cast<size_t>(row) * 320u;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c8 = lane; c8 < 320; c8 += 32) {
            uint4 pk = w_row[c8];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(pk.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(pk.y >> 16));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(pk.z >> 16));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(pk.w >> 16));
            const int idx4 = c8 * 2;
            const int base9 = (idx4 >> 3) * 9 + (idx4 & 7);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_b) {
                    float4 u = smem_x9[t * 80 * 9 + base9];
                    float4 v = smem_x9[t * 80 * 9 + base9 + 1];
                    a0[t] += w0 * u.x + w2 * u.z + w4 * v.x + w6 * v.z;
                    a1[t] += w1 * u.y + w3 * u.w + w5 * v.y + w7 * v.w;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_b) {
                float acc = warp_sum(a0[t] + a1[t]);
                if (lane == 0) {
                    logits512_batch[static_cast<size_t>(b_base + t) * kExp + row] = acc;
                }
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` Single-Pass `B <= 9` Batched BF16 Router (`[512, 2560] x [B, 2560]^T`, Issue #419):
// Stages `9` tokens in `5` `128`-`float4` (`64`-`c8`) tiles in `smem_x9[9][16 * 9]` (`20,736 B` SMEM ->
// `3 CTAs/SM` inside `64 KiB` carveout preserving full `64 KiB` L1 cache!), reading `w_bf16_u128` (`2.5 MiB`)
// ONCE across all `B <= 9` verify tokens (`9x` less weight traffic than `regx`, `0` bank conflicts, `STACK: 0`).
// Grid: `(64, ceil(b_count / 9))`, Block: `256` (`8` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 2) q38_bf16_router_512_b9(
    const uint4* __restrict__ w_bf16_u128, // [512, 320]
    const float4* __restrict__ x4_batch,   // [b_count, 640]
    float* __restrict__ logits512_batch,   // [b_count, 512]
    int32_t b_count) {
    __shared__ float4 smem_x9[9][16 * 9];  // `20,736 B` SMEM (`3 CTAs/SM`, `0` bank conflicts!)
    const int tid = threadIdx.x;
    const int half_blk = tid >> 7;         // 0..1 (2 tokens staged in parallel!)
    const int ltid = tid & 127;            // 0..127 (`16` groups × `8` `float4`s)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int b_base = blockIdx.y * 9;
    const int n_b = ((b_count - b_base) < 9) ? (b_count - b_base) : 9;

    pdl_wait();
    float a0[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4* w_row = (row < kExp) ? (w_bf16_u128 + static_cast<size_t>(row) * 320u) : nullptr;

    for (int q = 0; q < 5; ++q) {
        const int i4_base = q * 128;
        const int c8_base = q * 64;
        for (int t = half_blk; t < n_b; t += 2) {
            smem_x9[t][(ltid >> 3) * 9 + (ltid & 7)] =
                x4_batch[static_cast<size_t>(b_base + t) * 640u + i4_base + ltid];
        }
        __syncthreads();

        if (row < kExp) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int c8_rel = step * 32 + lane;
                const uint4 pk = __ldg(w_row + c8_base + c8_rel);
                const float w0 = bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu));
                const float w1 = bf16_to_f32(static_cast<uint16_t>(pk.x >> 16));
                const float w2 = bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu));
                const float w3 = bf16_to_f32(static_cast<uint16_t>(pk.y >> 16));
                const float w4 = bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu));
                const float w5 = bf16_to_f32(static_cast<uint16_t>(pk.z >> 16));
                const float w6 = bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu));
                const float w7 = bf16_to_f32(static_cast<uint16_t>(pk.w >> 16));
                const int idx4 = c8_rel * 2;
                const int base9 = (idx4 >> 3) * 9 + (idx4 & 7);
                #pragma unroll
                for (int t = 0; t < 9; ++t) {
                    if (t < n_b) {
                        const float4 u = smem_x9[t][base9];
                        const float4 v = smem_x9[t][base9 + 1];
                        a0[t] += w0 * u.x + w2 * u.z + w4 * v.x + w6 * v.z;
                        a1[t] += w1 * u.y + w3 * u.w + w5 * v.y + w7 * v.w;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < kExp) {
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            if (t < n_b) {
                const float acc = warp_sum(a0[t] + a1[t]);
                if (lane == 0) {
                    logits512_batch[static_cast<size_t>(b_base + t) * kExp + row] = acc;
                }
            }
        }
    }
    pdl_trigger();
}

// Issue #322 Track 2: 0-ULP Register-x Cached 4-Row ILP BF16 Router Sweep (`[512, 2560] x [B, 2560]^T`).
// Attribution: clean-room distillation of Basalt (jesdga95/basalt, MIT, PR #970 by @HyacinthLo)
// & TensorFold (ashhart/TensorFold, Apache-2.0, PR #5626 by @joshuaswarren). No code copied.
// Cuts SMEM from 46,080 B -> 11,520 B (<= 16 KiB, 4 CTAs/SM), cuts redundant global `x` loads by
// 16x (`64` CTAs -> `4` CTAs per token), and holds `COLS = 4` L2-resident gate rows in flight per
// warp while preserving the EXACT `a0`/`a1` FMA order + `warp_sum(a0 + a1)` (`0-ULP` vs `B = 1`).
// Grid: `(4, b_count)`, Block: `256` (8 warps × 16 rows/warp = 128 rows/CTA; 4 sweeps of 4 rows).
extern "C" __global__ void __launch_bounds__(256, 4) q38_bf16_router_512_regx(
    const uint4* __restrict__ w_bf16_u128, // [512, 320]
    const float4* __restrict__ x4_batch,   // [b_count, 640]
    float* __restrict__ logits512_batch,   // [b_count, 512]
    int32_t b_count) {
    __shared__ float4 smem_x9[80 * 9];     // 11,520 B (<= 16 KiB)
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    if (b >= b_count) return;

    pdl_wait();
    const float4* src = x4_batch + static_cast<size_t>(b) * 640u;
    for (int i = tid; i < 640; i += 256) {
        smem_x9[(i >> 3) * 9 + (i & 7)] = src[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 128 + warp_id * 16;

    for (int grp = 0; grp < 4; ++grp) {
        const int r0 = row_base + grp * 4;
        const uint4* w0 = w_bf16_u128 + static_cast<size_t>(r0 + 0) * 320u;
        const uint4* w1 = w_bf16_u128 + static_cast<size_t>(r0 + 1) * 320u;
        const uint4* w2 = w_bf16_u128 + static_cast<size_t>(r0 + 2) * 320u;
        const uint4* w3 = w_bf16_u128 + static_cast<size_t>(r0 + 3) * 320u;
        float e0 = 0.0f, o0 = 0.0f;
        float e1 = 0.0f, o1 = 0.0f;
        float e2 = 0.0f, o2 = 0.0f;
        float e3 = 0.0f, o3 = 0.0f;
        for (int c8 = lane; c8 < 320; c8 += 32) {
            const int idx4 = c8 * 2;
            const int base9 = (idx4 >> 3) * 9 + (idx4 & 7);
            const float4 u = smem_x9[base9];
            const float4 v = smem_x9[base9 + 1];
            {
                const uint4 pk = w0[c8];
                e0 += bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                    + bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
                o0 += bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                    + bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
            }
            {
                const uint4 pk = w1[c8];
                e1 += bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                    + bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
                o1 += bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                    + bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
            }
            {
                const uint4 pk = w2[c8];
                e2 += bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                    + bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
                o2 += bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                    + bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
            }
            {
                const uint4 pk = w3[c8];
                e3 += bf16_to_f32(static_cast<uint16_t>(pk.x & 0xFFFFu)) * u.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.y & 0xFFFFu)) * u.z
                    + bf16_to_f32(static_cast<uint16_t>(pk.z & 0xFFFFu)) * v.x
                    + bf16_to_f32(static_cast<uint16_t>(pk.w & 0xFFFFu)) * v.z;
                o3 += bf16_to_f32(static_cast<uint16_t>(pk.x >> 16)) * u.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.y >> 16)) * u.w
                    + bf16_to_f32(static_cast<uint16_t>(pk.z >> 16)) * v.y
                    + bf16_to_f32(static_cast<uint16_t>(pk.w >> 16)) * v.w;
            }
        }
        const float acc0 = warp_sum(e0 + o0);
        const float acc1 = warp_sum(e1 + o1);
        const float acc2 = warp_sum(e2 + o2);
        const float acc3 = warp_sum(e3 + o3);
        if (lane == 0) {
            float* dst = logits512_batch + static_cast<size_t>(b) * kExp + r0;
            dst[0] = acc0;
            dst[1] = acc1;
            dst[2] = acc2;
            dst[3] = acc3;
        }
    }
    pdl_trigger();
}

// Batched Softmax Top-10 (`Grid (1, B)`, `Block 256`)
extern "C" __global__ void q38_softmax_topk10_batch(
    const float* logits512_batch,          // [B, 512]
    int32_t* sel_ids10_batch,              // [B, 10]
    float* sel_wts11_batch) {              // [B, 11]
    __shared__ float smem_p[512];
    __shared__ float smem_red[8];
    __shared__ int smem_idx[8];
    __shared__ float smem_topw[10];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;

    pdl_wait();
    const float* logits512 = logits512_batch + static_cast<size_t>(b) * kExp;
    int32_t* sel_ids10 = sel_ids10_batch + static_cast<size_t>(b) * kTopK;
    float* sel_wts11 = sel_wts11_batch + static_cast<size_t>(b) * 11u;

    float v0 = logits512[tid * 2];
    float v1 = logits512[tid * 2 + 1];
    float m = fmaxf(v0, v1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
    }
    if (lane == 0) smem_red[warp_id] = m;
    __syncthreads();
    if (warp_id == 0) {
        float bm = (lane < 8) ? smem_red[lane] : -1e30f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, mask));
        }
        if (lane == 0) smem_red[0] = bm;
    }
    __syncthreads();
    const float max_l = smem_red[0];
    // Every warp must read the maximum before warp 0 reuses the slot for its sum.
    __syncthreads();

    float e0 = ptx_exp(v0 - max_l);
    float e1 = ptx_exp(v1 - max_l);
    float es = warp_sum(e0 + e1);
    if (lane == 0) smem_red[warp_id] = es;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem_red[0] = ptx_rcp(tot);
    }
    __syncthreads();
    const float inv_z = smem_red[0];
    smem_p[tid * 2] = e0 * inv_z;
    smem_p[tid * 2 + 1] = e1 * inv_z;
    __syncthreads();

    float sum_top = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        float p0 = smem_p[tid * 2];
        float p1 = smem_p[tid * 2 + 1];
        float bw = p0;
        int bi = tid * 2;
        if (p1 > bw) {
            bw = p1;
            bi = tid * 2 + 1;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ow = __shfl_xor_sync(0xFFFFFFFFu, bw, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
            if (ow > bw || (ow == bw && oi < bi)) {
                bw = ow;
                bi = oi;
            }
        }
        if (lane == 0) {
            smem_red[warp_id] = bw;
            smem_idx[warp_id] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fw = smem_red[0];
            int fi = smem_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (smem_red[w] > fw || (smem_red[w] == fw && smem_idx[w] < fi)) {
                    fw = smem_red[w];
                    fi = smem_idx[w];
                }
            }
            sel_ids10[k] = fi;
            smem_topw[k] = fw;
            smem_p[fi] = -1.0f;
        }
        __syncthreads();
        sum_top += (tid == 0) ? smem_topw[k] : 0.0f;
    }
    if (tid == 0) {
        float inv_top = ptx_rcp(fmaxf(sum_top, 1e-20f));
        for (int k = 0; k < kTopK; ++k) {
            sel_wts11[k] = smem_topw[k] * inv_top;
        }
    }
    pdl_trigger();
}

// Grouped Active-Expert Planner for `1 <= b_count <= 64` (`Grid (1, 1)`, `Block 512`, `< 2 us`!)
// Groups `(b, k)` routed pairs by expert `ex ∈ 0..511` so each active expert's weights are read ONCE!
extern "C" __global__ void q38_moe_build_plan_b64(
    const int32_t* sel_ids10_batch,        // [b_count, 10]
    int32_t b_count,
    int32_t* expert_offsets,               // [513] (`expert_offsets[512] == b_count * 10`)
    int32_t* expert_pairs) {               // [640] (`(b << 8) | k`)
    __shared__ int32_t smem_sel[640];
    __shared__ int32_t smem_warp_tot[16];

    const int tid = threadIdx.x; // 0..511 (`1` thread per expert!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_pairs = b_count * kTopK;

    pdl_wait();
    for (int i = tid; i < total_pairs; i += 512) {
        smem_sel[i] = sel_ids10_batch[i];
    }
    __syncthreads();

    int cnt = 0;
    for (int i = 0; i < total_pairs; ++i) {
        if (smem_sel[i] == tid) cnt += 1;
    }

    // Exclusive prefix sum across 512 threads (`16` warps)
    int prefix = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
        if (lane >= off) prefix += n;
    }
    if (lane == 31) smem_warp_tot[warp_id] = prefix;
    __syncthreads();

    if (warp_id == 0) {
        int wt = (lane < 16) ? smem_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 16) smem_warp_tot[lane] = wt;
    }
    __syncthreads();

    const int warp_base = (warp_id > 0) ? smem_warp_tot[warp_id - 1] : 0;
    const int excl_start = warp_base + prefix - cnt;
    expert_offsets[tid] = excl_start;
    if (tid == 511) {
        expert_offsets[512] = excl_start + cnt;
    }

    if (cnt > 0) {
        int wr = excl_start;
        for (int i = 0; i < total_pairs; ++i) {
            if (smem_sel[i] == tid) {
                int b = i / kTopK;
                int k = i - b * kTopK;
                expert_pairs[wr] = (b << 8) | k;
                wr += 1;
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` XOR-Swizzled K-Sliced Grouped Active-Expert Z24 `moe_up_swiglu` (`Grid (80, 513)`, `Block 512`,
// `2` CTAs/SM = `32` warps/SM, `R = 7` rows × `32`-group K-slices, `30,976 B` SMEM -> full `64 KiB` L1!).
// `blockIdx.y ∈ 0..511`: routed expert `ex`; `blockIdx.y == 512`: Shared Expert (`b = 0..b_count-1`).
extern "C" __global__ __launch_bounds__(512, 2) void q38_moe_up_grouped_z24(
    const uint4* __restrict__ sw_gate_w,
    const uint32_t* __restrict__ sw_gate_sb_lo,
    const uint32_t* __restrict__ sw_gate_sb_hi,
    const uint4* __restrict__ sw_up_w,
    const uint32_t* __restrict__ sw_up_sb_lo,
    const uint32_t* __restrict__ sw_up_sb_hi,
    uint32_t packed_bases_m1,
    const uint4* __restrict__ sh_gu_gate_w,
    const uint32_t* __restrict__ sh_gu_sc,
    const uint32_t* __restrict__ sh_gu_bi,
    const float4* x4_batch,                // [b_count, 640]
    const int32_t* expert_offsets,         // [513]
    const int32_t* expert_pairs,           // [b_count * 10]
    int32_t b_count,
    float* sel_wts11_batch,                // [b_count, 11]
    float* act11_batch) {                  // [b_count, 11, 640]
    __shared__ float4 smem_x8[7][32][8];   // `28,672 B` XOR-swizzled (`0 B` padding!)
    __shared__ float smem_sum[7][33];      // `924 B`
    __shared__ float smem_gu[7][16];       // `448 B`
    __shared__ float smem_sg[7][32];       // `896 B` (`0` extra scalar-gate regs!)
    __shared__ int smem_pairs[8];          // `32 B` -> `30,976 B` total (`<= 31,744 B`, `2` CTAs/SM!)

    const int ex = blockIdx.y;
    pdl_wait();
    const int start = (ex < kExp) ? expert_offsets[ex] : 0;
    const int end = (ex < kExp) ? expert_offsets[ex + 1] : b_count;
    if (start >= end) {
        pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;           // 0..511
    const int warp_id = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int m = blockIdx.x * 8 + (warp_id >> 1);
    const int is_up = warp_id & 1;

    for (int base_i = start; base_i < end; base_i += 7) {
        const int n_sub = ((end - base_i) < 7) ? (end - base_i) : 7;
        if (tid < 7) {
            smem_pairs[tid] = (tid < n_sub)
                ? ((ex < kExp) ? expert_pairs[base_i + tid] : (((base_i + tid) << 8) | 10))
                : 0;
        }
        if (ex >= kExp && blockIdx.x == 0 && warp_id == 0) {
            #pragma unroll
            for (int t = 0; t < 7; ++t) {
                smem_sg[t][lane] = 0.0f;
            }
        }
        __syncthreads();

        float acc[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // 3 K-slices of `32, 32, 16` groups visit exact `g = lane, 32 + lane, 64 + lane` (`0-ULP` invariant!).
        for (int s = 0; s < 3; ++s) {
            const int g_base = s * 32;
            const int slice_groups = (s < 2) ? 32 : 16;
            const int row_sub = tid >> 8;        // 0..1 (`512` threads stage `2` rows per step!)
            const int g_loc = (tid >> 3) & 31;   // 0..31
            const int sub = tid & 7;             // 0..7

            #pragma unroll
            for (int t_pair = 0; t_pair < 7; t_pair += 2) {
                const int t = t_pair + row_sub;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const bool valid = (t < n_sub) && (g_loc < slice_groups);
                if (valid) {
                    const int b_t = smem_pairs[t] >> 8;
                    v = x4_batch[static_cast<size_t>(b_t) * 640u + static_cast<size_t>(g_base + g_loc) * 8u + sub];
                    smem_x8[t][g_loc][sub ^ (g_loc & 7)] = v;
                }
                float s_val = (v.x + v.y) + (v.z + v.w);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 4);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 2);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 1);
                if (valid && sub == 0) {
                    smem_sum[t][g_loc] = s_val;
                }
            }
            __syncthreads();

            const int g = g_base + lane;
            const int swz = lane & 7;
            if (g < 80) {
                if (ex < kExp) {
                    const Z24ExpertProj p_routed = resolve_z24_expert_proj(
                        is_up ? sw_up_w : sw_gate_w,
                        is_up ? sw_up_sb_lo : sw_gate_sb_lo,
                        is_up ? sw_up_sb_hi : sw_gate_sb_hi,
                        ex, kMoeFf, m);
                    const uint32_t base_sc_m1 = is_up ? ((packed_bases_m1 >> 16) & 0xFFu) : (packed_bases_m1 & 0xFFu);
                    const uint32_t base_bi_m1 = is_up ? ((packed_bases_m1 >> 24) & 0xFFu) : ((packed_bases_m1 >> 8) & 0xFFu);
                    const uint4 pk = p_routed.w[p_routed.row_offset * 80u + static_cast<size_t>(g)];
                    float sc, bi;
                    load_z24_sb_pair(
                        p_routed.sb_lo, p_routed.sb_hi,
                        p_routed.row_offset * 80u + static_cast<size_t>(g),
                        base_sc_m1, base_bi_m1, &sc, &bi);
                    #pragma unroll
                    for (int t = 0; t < 7; ++t) {
                        if (t < n_sub) {
                            acc[t] += dot_q4_group32_swz8(pk, sc, bi, smem_x8[t][lane], swz, smem_sum[t][lane]);
                        }
                    }
                } else {
                    const size_t sh_row = static_cast<size_t>(is_up * kMoeFf + m);
                    #pragma unroll
                    for (int t = 0; t < 7; ++t) {
                        if (t < n_sub) {
                            acc[t] += shared_group_dot_swz8(
                                sh_gu_gate_w, sh_gu_sc, sh_gu_bi,
                                sh_row * 80u + static_cast<size_t>(g),
                                smem_x8[t][lane], swz, smem_sum[t][lane]);
                        }
                    }
                    if (blockIdx.x == 0 && warp_id == 0) {
                        #pragma unroll
                        for (int t = 0; t < 7; ++t) {
                            if (t < n_sub) {
                                smem_sg[t][lane] += shared_group_dot_swz8(
                                    sh_gu_gate_w, sh_gu_sc, sh_gu_bi,
                                    1280u * 80u + static_cast<size_t>(g),
                                    smem_x8[t][lane], swz, smem_sum[t][lane]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (ex >= kExp && blockIdx.x == 0 && warp_id == 0) {
            #pragma unroll
            for (int t = 0; t < 7; ++t) {
                if (t < n_sub) {
                    float sg = warp_sum(smem_sg[t][lane]);
                    if (lane == 0) {
                        int b_t = smem_pairs[t] >> 8;
                        sel_wts11_batch[static_cast<size_t>(b_t) * 11u + 10u] = ptx_sigmoid(sg);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 7; ++t) {
            if (t < n_sub) {
                float dot = warp_sum(acc[t]);
                if (lane == 0) smem_gu[t][warp_id] = dot;
            }
        }
        __syncthreads();

        if (lane == 0 && is_up == 0) {
            #pragma unroll
            for (int t = 0; t < 7; ++t) {
                if (t < n_sub) {
                    int pr = smem_pairs[t];
                    int b_t = pr >> 8;
                    int k_t = pr & 0xFF;
                    float g = smem_gu[t][warp_id];
                    float u = smem_gu[t][warp_id + 1];
                    act11_batch[(static_cast<size_t>(b_t) * 11u + k_t) * kMoeFf + m] = ptx_silu(g) * u;
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// `0-ULP` XOR-Swizzled Grouped Active-Expert Z24 `moe_down` (`Grid (40, 513)`, `Block 256`,
// `R = 12` tokens/tile = `31,728 B` SMEM <= `31,744 B` -> `2` CTAs/SM & `64 KiB` L1!).
// Writes exact weighted partial `dot * wt` into `down_part [b_count, 11, 2560]` (`7.03 MiB` in L2 cache!).
extern "C" __global__ __launch_bounds__(256, 2) void q38_moe_down_grouped_z24(
    const uint4* __restrict__ sw_down_w,
    const uint32_t* __restrict__ sw_down_sb_lo,
    const uint32_t* __restrict__ sw_down_sb_hi,
    uint32_t down_bases_m1,
    const uint4* __restrict__ sh_down_w,
    const uint32_t* __restrict__ sh_down_sc,
    const uint32_t* __restrict__ sh_down_bi,
    const float4* act11_4_batch,           // [b_count * 11, 160]
    const int32_t* expert_offsets,         // [513]
    const int32_t* expert_pairs,           // [b_count * 10]
    const float* sel_wts11_batch,          // [b_count, 11]
    int32_t b_count,
    float* down_part_out) {                // [b_count, 11, 2560]
    __shared__ float4 smem_a8[12][20][8];  // `30,720 B` XOR-swizzled (`0 B` padding!)
    __shared__ float smem_asum[12][20];    // `960 B`
    __shared__ int smem_pairs[12];         // `48 B` -> `31,728 B` total (`<= 31,744 B`, `2` CTAs/SM!)

    const int ex = blockIdx.y;
    pdl_wait();
    const int start = (ex < kExp) ? expert_offsets[ex] : 0;
    const int end = (ex < kExp) ? expert_offsets[ex + 1] : b_count;
    if (start >= end) {
        pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;           // 0..255 (`32` groups/step = `20` groups in `1` step!)
    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int sub_row = lane >> 2;         // 0..7
    const int sub_lane = lane & 3;         // 0..3 (`4` lanes/row -> `5` iters = `20` groups, `0` idle lanes!)
    const int row = blockIdx.x * 64 + warp_id * 8 + sub_row;
    const uint32_t lane4_mask = 0xFu << (sub_row * 4);
    const uint32_t base_sc_m1 = down_bases_m1 & 0xFFu;
    const uint32_t base_bi_m1 = (down_bases_m1 >> 8) & 0xFFu;

    Z24ExpertProj p_down = {};
    if (ex < kExp && row < kD) {
        p_down = resolve_z24_expert_proj(sw_down_w, sw_down_sb_lo, sw_down_sb_hi, ex, kD, row);
    }

    const int g_stage = tid >> 3;          // 0..31 (`< 20` stages all `20` groups in 1 pass per row!)
    const int sub_stage = tid & 7;

    for (int base_i = start; base_i < end; base_i += 12) {
        const int n_sub = ((end - base_i) < 12) ? (end - base_i) : 12;
        if (tid < 12) {
            smem_pairs[tid] = (tid < n_sub)
                ? ((ex < kExp) ? expert_pairs[base_i + tid] : (((base_i + tid) << 8) | 10))
                : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if (t < n_sub) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (g_stage < 20) {
                    int pr = smem_pairs[t];
                    int b_t = pr >> 8;
                    int k_t = pr & 0xFF;
                    const float4* src_a = act11_4_batch + (static_cast<size_t>(b_t) * 11u + k_t) * 160u;
                    v = src_a[g_stage * 8 + sub_stage];
                    smem_a8[t][g_stage][sub_stage ^ (g_stage & 7)] = v;
                }
                float s_val = (v.x + v.y) + (v.z + v.w);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 4);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 2);
                s_val += __shfl_xor_sync(0xFFFFFFFFu, s_val, 1);
                if (g_stage < 20 && sub_stage == 0) {
                    smem_asum[t][g_stage] = s_val;
                }
            }
        }
        __syncthreads();

        if (row < kD) {
            float dot[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (ex < kExp) {
                const uint4* rw = p_down.w + p_down.row_offset * 20u;
                const size_t g_base = p_down.row_offset * 20u;
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int g = it * 4 + sub_lane;
                    const int swz = g & 7;
                    uint4 pk = rw[g];
                    float sc, bi;
                    load_z24_sb_pair(p_down.sb_lo, p_down.sb_hi, g_base + static_cast<size_t>(g), base_sc_m1, base_bi_m1, &sc, &bi);
                    #pragma unroll
                    for (int t = 0; t < 12; ++t) {
                        if (t < n_sub) {
                            dot[t] += dot_q4_group32_swz8(pk, sc, bi, smem_a8[t][g], swz, smem_asum[t][g]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int g = it * 4 + sub_lane;
                    const int swz = g & 7;
                    #pragma unroll
                    for (int t = 0; t < 12; ++t) {
                        if (t < n_sub) {
                            dot[t] += shared_group_dot_swz8(
                                sh_down_w, sh_down_sc, sh_down_bi,
                                static_cast<size_t>(row) * 20u + static_cast<size_t>(g),
                                smem_a8[t][g], swz, smem_asum[t][g]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if (t < n_sub) {
                    float d_val = dot[t];
                    d_val += __shfl_xor_sync(lane4_mask, d_val, 2);
                    d_val += __shfl_xor_sync(lane4_mask, d_val, 1);
                    if (sub_lane == 0) {
                        int pr = smem_pairs[t];
                        int b_t = pr >> 8;
                        int k_t = pr & 0xFF;
                        size_t slot = static_cast<size_t>(b_t) * 11u + k_t;
                        down_part_out[slot * kD + row] = d_val * sel_wts11_batch[slot];
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// `0-ULP` Exact `(0..4) + (5..10)` MoE Down Combine (`Grid (10, B)`, `Block 256`)
extern "C" __global__ void q38_moe_combine11_batch(
    const float* down_part,                // [B, 11, 2560]
    float* moe_out_batch) {                // [B, 2560]
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    pdl_wait();
    if (d < kD) {
        const float* p = down_part + static_cast<size_t>(b) * (11u * kD) + d;
        float even_sum = ((((0.0f + p[0 * kD]) + p[1 * kD]) + p[2 * kD]) + p[3 * kD]) + p[4 * kD];
        float odd_sum  = (((((0.0f + p[5 * kD]) + p[6 * kD]) + p[7 * kD]) + p[8 * kD]) + p[9 * kD]) + p[10 * kD];
        moe_out_batch[static_cast<size_t>(b) * kD + d] = even_sum + odd_sum;
    }
    pdl_trigger();
}

// Batched `1024`-thread `float4` ArgMax (`Grid (B, 1)`, `Block 1024`) + `*pos_ptr += b_count`
extern "C" __global__ void q38_argmax_fast_batch(
    const float4* logits4_batch,           // [B, 62080]
    int32_t* out_toks,                     // [B]
    int32_t* pos_ptr,
    int32_t b_count) {
    __shared__ float smem_val[32];
    __shared__ int smem_idx[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const float4* logits4 = logits4_batch + static_cast<size_t>(b) * (kVocab / 4);
    float best_v = -1e30f;
    int best_i = 0;
    for (int i4 = tid; i4 < (kVocab / 4); i4 += 1024) {
        float4 v4 = logits4[i4];
        const int base = i4 * 4;
        if (v4.x > best_v) { best_v = v4.x; best_i = base; }
        if (v4.y > best_v) { best_v = v4.y; best_i = base + 1; }
        if (v4.z > best_v) { best_v = v4.z; best_i = base + 2; }
        if (v4.w > best_v) { best_v = v4.w; best_i = base + 3; }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        smem_val[warp_id] = best_v;
        smem_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
        float fv = smem_val[lane];
        int fi = smem_idx[lane];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, mask);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, fi, mask);
            if (ov > fv || (ov == fv && oi < fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (lane == 0) {
            out_toks[b] = fi;
            if (b == 0 && pos_ptr != nullptr && b_count != 0) {
                *pos_ptr += b_count;
            }
        }
    }
    pdl_trigger();
}

extern "C" __global__ void q38_add_pos(int32_t* pos_ptr, int32_t delta) {
    pdl_wait();
    if (threadIdx.x == 0) {
        *pos_ptr += delta;
    }
    pdl_trigger();
}

// ============================================================================
// 10. `v1.0.0` Low-Latency Multi-Row Speculative Verify (`1 <= B <= 8`) &
//     `O(1)` Per-Row Recurrent Checkpointing (`#248` Track 3)
// ============================================================================

template <int MAX_T>
__device__ __forceinline__ void warp_dot_q4_row_smem9_multi(
    const uint4* __restrict__ row_w,
    const uint32_t* __restrict__ row_sc_u32,
    const uint32_t* __restrict__ row_bi_u32,
    const float4* smem_x9_all,
    int n_b,
    int lane,
    float* out_acc) {
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        out_acc[t] = 0.0f;
    }
    for (int g = lane; g < 80; g += 32) {
        const uint4 pk = row_w[g];
        const float sc = load_bf16_from_u32_array(row_sc_u32, g);
        const float bi = load_bf16_from_u32_array(row_bi_u32, g);
        float a0[MAX_T], a1[MAX_T], a2[MAX_T], a3[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f;
        }
        #pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
            const float q0 = static_cast<float>(w & 0xFu);
            const float q1 = static_cast<float>((w >> 4) & 0xFu);
            const float q2 = static_cast<float>((w >> 8) & 0xFu);
            const float q3 = static_cast<float>((w >> 12) & 0xFu);
            const float q4 = static_cast<float>((w >> 16) & 0xFu);
            const float q5 = static_cast<float>((w >> 20) & 0xFu);
            const float q6 = static_cast<float>((w >> 24) & 0xFu);
            const float q7 = static_cast<float>((w >> 28) & 0xFu);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_b) {
                    const float4* grp9 = smem_x9_all + (t * 80 + g) * 9;
                    const float4 x0 = grp9[w_idx * 2];
                    const float4 x1 = grp9[w_idx * 2 + 1];
                    a0[t] = __fmaf_rn(q0, x0.x, a0[t]);
                    a1[t] = __fmaf_rn(q1, x0.y, a1[t]);
                    a2[t] = __fmaf_rn(q2, x0.z, a2[t]);
                    a3[t] = __fmaf_rn(q3, x0.w, a3[t]);
                    a0[t] = __fmaf_rn(q4, x1.x, a0[t]);
                    a1[t] = __fmaf_rn(q5, x1.y, a1[t]);
                    a2[t] = __fmaf_rn(q6, x1.z, a2[t]);
                    a3[t] = __fmaf_rn(q7, x1.w, a3[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_b) {
                const float dot_nx = (a0[t] + a1[t]) + (a2[t] + a3[t]);
                out_acc[t] += __fmaf_rn(dot_nx, sc, bi * smem_x9_all[(t * 80 + g) * 9 + 8].x);
            }
        }
    }
}

// Zero-loop `2`-CTAs/SM `cols == 2560` Q4 GEMV for `1 <= b_count <= 2` (`23,040 B <= 31,744 B` SMEM -> `2` CTAs/SM = `32` warps/SM!)
// Grid: `(ceil(rows / 32), 1)`, Block: `512` (`2` rows/warp = `32` rows/CTA)
extern "C" __global__ void q38_q4_gemv_2560_b2(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const float4* x4_batch,                // [b_count, 640]
    float* y_batch,                        // [b_count, rows]
    int32_t rows,
    int32_t b_count,
    int32_t post_mode) {
    __shared__ float4 smem_x9[2 * 80 * 9]; // `23,040` B <= `31,744` B (`2` CTAs/SM under `64 KiB` carveout!)

    const int tid = threadIdx.x;
    pdl_wait();
    for (int t = 0; t < b_count; ++t) {
        stage_x_groups_smem9(x4_batch + static_cast<size_t>(t) * 640u, smem_x9 + t * 80 * 9, 80, tid, 512);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 32 + warp_id * 2;
    const int row1 = row0 + 1;

    if (row0 < rows) {
        const bool has_r1 = (row1 < rows);
        const uint4* rw0 = w_u128 + static_cast<size_t>(row0) * 80u;
        const uint32_t* rsc0 = sc_u32 + static_cast<size_t>(row0) * 40u;
        const uint32_t* rbi0 = bi_u32 + static_cast<size_t>(row0) * 40u;
        const uint4* rw1 = has_r1 ? (w_u128 + static_cast<size_t>(row1) * 80u) : rw0;
        const uint32_t* rsc1 = has_r1 ? (sc_u32 + static_cast<size_t>(row1) * 40u) : rsc0;
        const uint32_t* rbi1 = has_r1 ? (bi_u32 + static_cast<size_t>(row1) * 40u) : rbi0;

        if (b_count == 2) {
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            #pragma unroll 1
            for (int g = lane; g < 80; g += 32) {
                const float4* sm0 = smem_x9 + g * 9;
                const float4* sm1 = smem_x9 + (80 + g) * 9;
                uint4 pk0 = rw0[g];
                uint4 pk1 = rw1[g];
                float sc0 = load_bf16_from_u32_array(rsc0, g);
                float bi0 = load_bf16_from_u32_array(rbi0, g);
                float sc1 = load_bf16_from_u32_array(rsc1, g);
                float bi1 = load_bf16_from_u32_array(rbi1, g);
                acc00 += dot_q4_group32_smem9(pk0, sc0, bi0, sm0);
                acc10 += dot_q4_group32_smem9(pk1, sc1, bi1, sm0);
                acc01 += dot_q4_group32_smem9(pk0, sc0, bi0, sm1);
                acc11 += dot_q4_group32_smem9(pk1, sc1, bi1, sm1);
            }
            float v00 = warp_sum(acc00);
            float v01 = warp_sum(acc01);
            float v10 = warp_sum(acc10);
            float v11 = warp_sum(acc11);
            if (lane == 0) {
                if (post_mode == 1) {
                    v00 = ptx_silu(v00 * 0.25f);
                    v01 = ptx_silu(v01 * 0.25f);
                    v10 = ptx_silu(v10 * 0.25f);
                    v11 = ptx_silu(v11 * 0.25f);
                } else if (post_mode == 2) {
                    v00 = ptx_sigmoid(v00);
                    v01 = ptx_sigmoid(v01);
                    v10 = ptx_sigmoid(v10);
                    v11 = ptx_sigmoid(v11);
                }
                y_batch[row0] = v00;
                y_batch[static_cast<size_t>(rows) + row0] = v01;
                if (has_r1) {
                    y_batch[row1] = v10;
                    y_batch[static_cast<size_t>(rows) + row1] = v11;
                }
            }
        } else {
            float acc0[2];
            warp_dot_q4_row_smem9_multi<2>(rw0, rsc0, rbi0, smem_x9, b_count, lane, acc0);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t < b_count) {
                    float v = warp_sum(acc0[t]);
                    if (lane == 0) {
                        if (post_mode == 1) v = ptx_silu(v * 0.25f);
                        else if (post_mode == 2) v = ptx_sigmoid(v);
                        y_batch[static_cast<size_t>(t) * rows + row0] = v;
                    }
                }
            }
            if (has_r1) {
                float acc1[2];
                warp_dot_q4_row_smem9_multi<2>(rw1, rsc1, rbi1, smem_x9, b_count, lane, acc1);
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    if (t < b_count) {
                        float v = warp_sum(acc1[t]);
                        if (lane == 0) {
                            if (post_mode == 1) v = ptx_silu(v * 0.25f);
                            else if (post_mode == 2) v = ptx_sigmoid(v);
                            y_batch[static_cast<size_t>(t) * rows + row1] = v;
                        }
                    }
                }
            }
        }
    }
    pdl_trigger();
}

// Zero-loop `512`-thread `cols == 2560` Q4 GEMV for `1 <= b_count <= 4` (`46,080` B SMEM, `16` warps/CTA!)
// Grid: `(ceil(rows / 32), 1)`, Block: `512` (`2` rows/warp = `32` rows/CTA)
extern "C" __global__ void q38_q4_gemv_2560_b4(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const float4* x4_batch,                // [b_count, 640]
    float* y_batch,                        // [b_count, rows]
    int32_t rows,
    int32_t b_count,
    int32_t post_mode) {
    __shared__ float4 smem_x9[4 * 80 * 9]; // `46,080` B SMEM

    const int tid = threadIdx.x;
    pdl_wait();
    for (int t = 0; t < b_count; ++t) {
        stage_x_groups_smem9(x4_batch + static_cast<size_t>(t) * 640u, smem_x9 + t * 80 * 9, 80, tid, 512);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 32 + warp_id * 2;
    const int row1 = row0 + 1;

    if (row0 < rows) {
        float acc0[4];
        warp_dot_q4_row_smem9_multi<4>(
            w_u128 + static_cast<size_t>(row0) * 80u,
            sc_u32 + static_cast<size_t>(row0) * 40u,
            bi_u32 + static_cast<size_t>(row0) * 40u,
            smem_x9, b_count, lane, acc0);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < b_count) {
                float v = warp_sum(acc0[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(t) * rows + row0] = v;
                }
            }
        }
    }
    if (row1 < rows) {
        float acc1[4];
        warp_dot_q4_row_smem9_multi<4>(
            w_u128 + static_cast<size_t>(row1) * 80u,
            sc_u32 + static_cast<size_t>(row1) * 40u,
            bi_u32 + static_cast<size_t>(row1) * 40u,
            smem_x9, b_count, lane, acc1);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < b_count) {
                float v = warp_sum(acc1[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(t) * rows + row1] = v;
                }
            }
        }
    }
    pdl_trigger();
}

// `0-ULP` `5`-CTAs/SM Small-Batch Verify `moe_up_swiglu11_z24_bn` (`Grid (160, 11 * b_count)`, `Block 256`!)
// Eliminates all `41,040`-CTA empty-expert & `build_plan` fixed overhead for `1 <= b_count <= 8`!
extern "C" __global__ void q38_moe_up_swiglu11_z24_bn(
    const uint4* __restrict__ sw_gate_w,
    const uint32_t* __restrict__ sw_gate_sb_lo,
    const uint32_t* __restrict__ sw_gate_sb_hi,
    const uint4* __restrict__ sw_up_w,
    const uint32_t* __restrict__ sw_up_sb_lo,
    const uint32_t* __restrict__ sw_up_sb_hi,
    uint32_t packed_bases_m1,
    const uint4* __restrict__ sh_gu_gate_w,
    const uint32_t* __restrict__ sh_gu_sc,
    const uint32_t* __restrict__ sh_gu_bi,
    const float4* x4_batch,                // [b_count, 640]
    const int32_t* sel_ids10_batch,        // [b_count, 10]
    float* sel_wts11_batch,                // [b_count, 11]
    float* act11_batch) {                  // [b_count, 11, 640]
    __shared__ float4 smem_x9[80 * 9];     // `11,520` B SMEM -> `5` CTAs/SM = `40` warps/SM!
    __shared__ float smem_gu[8];

    const int tid = threadIdx.x;
    const int b = blockIdx.y / 11;
    const int k = blockIdx.y - b * 11;

    pdl_wait();
    stage_x_groups_smem9(x4_batch + static_cast<size_t>(b) * 640u, smem_x9, 80, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x * 4 + (warp_id >> 1);
    const int is_up = warp_id & 1;

    if (k < kTopK) {
        const int ex = sel_ids10_batch[static_cast<size_t>(b) * kTopK + k];
        const Z24ExpertProj p = resolve_z24_expert_proj(
            is_up ? sw_up_w : sw_gate_w,
            is_up ? sw_up_sb_lo : sw_gate_sb_lo,
            is_up ? sw_up_sb_hi : sw_gate_sb_hi,
            ex, kMoeFf, m);
        const uint32_t base_sc_m1 = is_up ? ((packed_bases_m1 >> 16) & 0xFFu) : (packed_bases_m1 & 0xFFu);
        const uint32_t base_bi_m1 = is_up ? ((packed_bases_m1 >> 24) & 0xFFu) : ((packed_bases_m1 >> 8) & 0xFFu);
        float dot = warp_dot_q4_row_z24_smem9(
            p.w + p.row_offset * 80u, p.sb_lo, p.sb_hi, p.row_offset * 80u, base_sc_m1, base_bi_m1, smem_x9, 80, lane);
        if (lane == 0) smem_gu[warp_id] = dot;
    } else {
        const size_t row = static_cast<size_t>(is_up * kMoeFf + m);
        float dot = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, row, 80, smem_x9, lane);
        if (lane == 0) smem_gu[warp_id] = dot;

        if (blockIdx.x == 0 && warp_id == 0) {
            float sg = shared_warp_dot(sh_gu_gate_w, sh_gu_sc, sh_gu_bi, 1280u, 80, smem_x9, lane);
            if (lane == 0) sel_wts11_batch[static_cast<size_t>(b) * 11u + 10u] = ptx_sigmoid(sg);
        }
    }
    __syncthreads();

    if (lane == 0 && is_up == 0) {
        float g = smem_gu[warp_id];
        float u = smem_gu[warp_id + 1];
        act11_batch[(static_cast<size_t>(b) * 11u + k) * kMoeFf + m] = ptx_silu(g) * u;
    }
    pdl_trigger();
}

// `0-ULP` `2`-CTAs/SM Small-Batch Verify `moe_down_combine11_z24_bn` (`Grid (80, b_count)`, `Block 256`!)
extern "C" __global__ void q38_moe_down_combine11_z24_bn(
    const uint4* __restrict__ sw_down_w,
    const uint32_t* __restrict__ sw_down_sb_lo,
    const uint32_t* __restrict__ sw_down_sb_hi,
    uint32_t down_bases_m1,
    const uint4* __restrict__ sh_down_w,
    const uint32_t* __restrict__ sh_down_sc,
    const uint32_t* __restrict__ sh_down_bi,
    const float4* act11_x4_batch,          // [b_count, 11, 160]
    const int32_t* sel_ids10_batch,        // [b_count, 10]
    const float* sel_wts11_batch,          // [b_count, 11]
    float* moe_out_batch) {                // [b_count, 2560]
    __shared__ float4 smem_a9[11 * 20 * 9]; // `31,680` B <= `31,744` B (`2` CTAs/SM under `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int32_t* sel_ids10 = sel_ids10_batch + static_cast<size_t>(b) * kTopK;
    const float* sel_wts11 = sel_wts11_batch + static_cast<size_t>(b) * 11u;

    pdl_wait();
    stage_x_groups_smem9(act11_x4_batch + static_cast<size_t>(b) * (11u * 160u), smem_a9, 11 * 20, tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_row = lane >> 2;
    const int sub_lane = lane & 3;
    const int pair_id = warp_id >> 1;
    const int is_odd = warp_id & 1;
    const int row = blockIdx.x * 32 + pair_id * 8 + sub_row;

    const uint32_t base_sc_m1 = down_bases_m1 & 0xFFu;
    const uint32_t base_bi_m1 = (down_bases_m1 >> 8) & 0xFFu;

    float sum_y = 0.0f;
    if (row < kD) {
        const uint32_t lane4_mask = 0xFu << (sub_row * 4);
        const int k_start = is_odd ? 5 : 0;
        const int k_end = is_odd ? 10 : 5;
        for (int k = k_start; k < k_end; ++k) {
            const int ex = sel_ids10[k];
            const float wt = sel_wts11[k];
            const Z24ExpertProj p = resolve_z24_expert_proj(
                sw_down_w, sw_down_sb_lo, sw_down_sb_hi, ex, kD, row);
            const uint4* rw = p.w + p.row_offset * 20u;
            const size_t g_base = p.row_offset * 20u;
            const float4* a_k = smem_a9 + k * 20 * 9;

            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int g = it * 4 + sub_lane;
                uint4 pk = rw[g];
                float sc, bi;
                load_z24_sb_pair(p.sb_lo, p.sb_hi, g_base + static_cast<size_t>(g), base_sc_m1, base_bi_m1, &sc, &bi);
                dot += dot_q4_group32_smem9(pk, sc, bi, a_k + g * 9);
            }
            dot += __shfl_xor_sync(lane4_mask, dot, 2);
            dot += __shfl_xor_sync(lane4_mask, dot, 1);
            sum_y += dot * wt;
        }
        if (is_odd) {
            const float4* a_sh = smem_a9 + 10 * 20 * 9;
            float sh_dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int g = it * 4 + sub_lane;
                sh_dot += shared_group_dot(sh_down_w, sh_down_sc, sh_down_bi, row * 20u + g, a_sh + g * 9);
            }
            sh_dot += __shfl_xor_sync(lane4_mask, sh_dot, 2);
            sh_dot += __shfl_xor_sync(lane4_mask, sh_dot, 1);
            sum_y += sh_dot * sel_wts11[10];
        }
    }
    __syncthreads();

    float* smem_part = reinterpret_cast<float*>(smem_a9);
    if (sub_lane == 0 && row < kD) {
        smem_part[warp_id * 8 + sub_row] = sum_y;
    }
    __syncthreads();

    if (is_odd == 0 && sub_lane == 0 && row < kD) {
        moe_out_batch[static_cast<size_t>(b) * kD + row] =
            smem_part[warp_id * 8 + sub_row] + smem_part[(warp_id + 1) * 8 + sub_row];
    }
    pdl_trigger();
}

// Layer 1 causal PLE inject with `O(1)` per-row `ple_hist9` checkpoint (`Grid (4, 1)`, `Block 256`)
extern "C" __global__ void q38_ple_inject_ckpt_b8(
    float* hc_batch,                          // [b_count, 10240]
    const float* kv_batch,                    // [b_count, 12800]
    const float* __restrict__ norm_key_w,     // [4, 2560]
    const float* __restrict__ norm_query_w,   // [4, 2560]
    const float* __restrict__ norm_conv_w,    // [4, 2560]
    const float4* __restrict__ conv_w4,       // [4, 2560]
    float* ple_hist9,                         // [9, 10240]
    float* ple_ckpt_out,                      // [(b_count - 1), 9, 10240] or nullptr
    const int32_t* pos0_ptr,
    int32_t b_count) {
    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float smem_c[8];
    __shared__ float smem_scalars[4];

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* nk_s = norm_key_w + s * kD;
    const float* nq_s = norm_query_w + s * kD;
    const float* nc_s = norm_conv_w + s * kD;
    const float4* cw_s = conv_w4 + s * kD;

    pdl_wait();
    const int pos0 = *pos0_ptr;

    for (int b = 0; b < b_count; ++b) {
        const int pos = pos0 + b;
        float* hc_s = hc_batch + static_cast<size_t>(b) * kHcD + s * kD;
        const float* kv_b = kv_batch + static_cast<size_t>(b) * (kHcD + kD);
        const float* kr_s = kv_b + s * kD;
        const float* val_raw = kv_b + kHcD;

        float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
        for (int d = tid; d < kD; d += 256) {
            float kv = kr_s[d];
            float qv = hc_s[d];
            float vv = val_raw[d];
            sq_k += kv * kv;
            sq_q += qv * qv;
            sq_v += vv * vv;
        }
        sq_k = warp_sum(sq_k);
        sq_q = warp_sum(sq_q);
        sq_v = warp_sum(sq_v);
        if (lane == 0) {
            smem_a[warp_id] = sq_k;
            smem_b[warp_id] = sq_q;
            smem_c[warp_id] = sq_v;
        }
        __syncthreads();
        if (warp_id == 0) {
            float tk = (lane < 8) ? smem_a[lane] : 0.0f;
            float tq = (lane < 8) ? smem_b[lane] : 0.0f;
            float tv = (lane < 8) ? smem_c[lane] : 0.0f;
            tk = warp_sum(tk);
            tq = warp_sum(tq);
            tv = warp_sum(tv);
            if (lane == 0) {
                smem_scalars[0] = ptx_rsqrt(tk * (1.0f / 2560.0f) + 1e-6f);
                smem_scalars[1] = ptx_rsqrt(tq * (1.0f / 2560.0f) + 1e-6f);
                smem_scalars[3] = tv * (1.0f / 2560.0f);
            }
        }
        __syncthreads();

        const float inv_k = smem_scalars[0];
        const float inv_q = smem_scalars[1];
        float dot = 0.0f;
        for (int d = tid; d < kD; d += 256) {
            dot += (kr_s[d] * inv_k * nk_s[d]) * (hc_s[d] * inv_q * nq_s[d]);
        }
        dot = warp_sum(dot);
        if (lane == 0) smem_a[warp_id] = dot;
        __syncthreads();
        if (warp_id == 0) {
            float td = (lane < 8) ? smem_a[lane] : 0.0f;
            td = warp_sum(td);
            if (lane == 0) {
                float g = td * 0.01976423537605237f;
                float g_abs = fabsf(g);
                float g_clamp = (g_abs < 1e-6f) ? 1e-6f : g_abs;
                float signed_sqrt = (g > 0.0f) ? ptx_sqrt(g_clamp) : ((g < 0.0f) ? -ptx_sqrt(g_clamp) : 0.0f);
                float sig = ptx_sigmoid(signed_sqrt);
                smem_scalars[2] = sig;
                smem_scalars[3] = ptx_rsqrt(sig * sig * smem_scalars[3] + 1e-6f);
            }
        }
        __syncthreads();

        const float sig_g = smem_scalars[2];
        const float inv_gv = smem_scalars[3];
        const int s_m9 = pos % 9;
        const int s_m6 = (pos + 3) % 9;
        const int s_m3 = (pos + 6) % 9;

        for (int d = tid; d < kD; d += 256) {
            const int ch = s * kD + d;
            float gv = sig_g * val_raw[d];
            float gvn = gv * inv_gv * nc_s[d];

            float x_m9 = ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch];
            float x_m6 = ple_hist9[static_cast<size_t>(s_m6) * kHcD + ch];
            float x_m3 = ple_hist9[static_cast<size_t>(s_m3) * kHcD + ch];
            ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch] = gvn;

            float4 cw = cw_s[d];
            float c_out = ptx_silu(cw.x * x_m9 + cw.y * x_m6 + cw.z * x_m3 + cw.w * gvn);
            hc_s[d] += gv + c_out;

            if (ple_ckpt_out != nullptr && (b + 1) < b_count) {
                float* dst_ckpt = ple_ckpt_out + static_cast<size_t>(b) * (9u * kHcD);
                #pragma unroll
                for (int sl = 0; sl < 9; ++sl) {
                    dst_ckpt[static_cast<size_t>(sl) * kHcD + ch] = ple_hist9[static_cast<size_t>(sl) * kHcD + ch];
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Causal Conv4 + SiLU with `O(1)` per-row `conv_hist3` checkpoint (`Grid (40, 1)`, `Block 256`)
extern "C" __global__ void q38_gdn_conv_silu_ckpt_b8(
    const float* gdn_in_batch,            // [b_count, 16480]
    const float4* __restrict__ conv_w4,   // [10240]
    float* conv_hist3,                    // [10240 * 3]
    float* conv_ckpt_out,                 // [(b_count - 1), 10240 * 3] or nullptr
    float* qkv_conv_batch,                // [b_count, 10240]
    int32_t b_count) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    float4 w = (c < 10240) ? conv_w4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    if (c < 10240) {
        float* h = conv_hist3 + c * 3;
        float h0 = h[0], h1 = h[1], h2 = h[2];
        for (int b = 0; b < b_count; ++b) {
            float x = gdn_in_batch[static_cast<size_t>(b) * 16480u + c];
            float y = ptx_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
            qkv_conv_batch[static_cast<size_t>(b) * 10240u + c] = y;
            h0 = h1;
            h1 = h2;
            h2 = x;
            if (conv_ckpt_out != nullptr && (b + 1) < b_count) {
                float* ck = conv_ckpt_out + static_cast<size_t>(b) * 30720u + c * 3;
                ck[0] = h0;
                ck[1] = h1;
                ck[2] = h2;
            }
        }
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
    pdl_trigger();
}

// `0-ULP` On-Chip `smem_S + s_hi` Causal GDN Recurrent Step with `O(1)` per-row `state_f32` checkpoint (`Grid (48, 1)`, `Block 128`)
// Keeps `[128, 128]` FP32 recurrent state on-chip across all `b = 0..b_count-1` (`1` DRAM load + `1` final store instead of `b_count` R+W sweeps!).
extern "C" __global__ void q38_gdn_recurrent_step_ckpt_b8(
    const float* qkv_conv_batch,          // [b_count, 10240]
    const float* gdn_in_batch,            // [b_count, 16480]
    const float* __restrict__ a_log,      // [48]
    const float* __restrict__ dt_bias,    // [48]
    const float* __restrict__ norm_w,     // [128]
    int32_t use_sigmoid_gate,
    int32_t b_count,
    float* state_f32,                     // [48 * 128 * 128]
    float* state_ckpt_out,                // [(b_count - 1), 48 * 128 * 128] or nullptr
    float* gdn_out_batch) {               // [b_count, 6144]
    __shared__ float smem_S[64][129];     // `33,024` B SMEM (`0` bank conflicts: stride `129` is odd!)
    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_red[4];
    __shared__ float smem_gate[3];

    const int vh = blockIdx.x;
    const int kh = vh / 3;
    const int dv = threadIdx.x;
    const int warp_id = dv >> 5;
    const int lane = dv & 31;
    const float nw_dv = norm_w[dv];
    const float al_vh = (dv == 0) ? a_log[vh] : 0.0f;
    const float dt_vh = (dv == 0) ? dt_bias[vh] : 0.0f;
    float* S_vh = state_f32 + static_cast<size_t>(vh) * 16384u;

    pdl_wait();
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        smem_S[dk][dv] = S_vh[dk * 128 + dv];
    }
    float s_hi[64];
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        s_hi[dk] = S_vh[(64 + dk) * 128 + dv];
    }
    __syncthreads();

    for (int b = 0; b < b_count; ++b) {
        const float* qkv_conv = qkv_conv_batch + static_cast<size_t>(b) * 10240u;
        const float* zba_buf = gdn_in_batch + static_cast<size_t>(b) * 16480u + 10240u;

        float qv = qkv_conv[kh * 128 + dv];
        float kv = qkv_conv[2048 + kh * 128 + dv];
        float q_sq = warp_sum(qv * qv);
        float k_sq = warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = q_sq;
        __syncthreads();
        float q_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float q_inv = ptx_rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
        __syncthreads();
        if (lane == 0) smem_red[warp_id] = k_sq;
        __syncthreads();
        float k_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        float k_inv = ptx_rsqrt(k_tot + 1e-6f);

        smem_q[dv] = qv * q_inv;
        smem_k[dv] = kv * k_inv;
        if (dv == 0) {
            float b_raw = zba_buf[6144 + vh];
            float a_raw = zba_buf[6192 + vh];
            float g = -ptx_exp(al_vh) * ptx_softplus(a_raw + dt_vh);
            smem_gate[0] = ptx_exp(g);
            smem_gate[1] = ptx_sigmoid(b_raw);
        }
        __syncthreads();

        const float decay = smem_gate[0];
        const float beta = smem_gate[1];

        float kv_mem = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            kv_mem += (smem_S[dk][dv] * decay) * smem_k[dk];
        }
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            kv_mem += (s_hi[dk] * decay) * smem_k[64 + dk];
        }
        const float v_val = qkv_conv[4096 + vh * 128 + dv];
        const float delta = (v_val - kv_mem) * beta;

        float* ck_vh = (state_ckpt_out != nullptr && (b + 1) < b_count)
            ? (state_ckpt_out + static_cast<size_t>(b) * 786432u + static_cast<size_t>(vh) * 16384u)
            : nullptr;

        float out_v = 0.0f;
        #pragma unroll 8
        for (int dk = 0; dk < 64; ++dk) {
            float s_new = gdn_update_value(smem_S[dk][dv], decay, smem_k[dk], delta);
            smem_S[dk][dv] = s_new;
            if (ck_vh != nullptr) {
                ck_vh[dk * 128 + dv] = s_new;
            }
            out_v += s_new * smem_q[dk];
        }
        #pragma unroll
        for (int dk = 0; dk < 64; ++dk) {
            float s_new = gdn_update_value(s_hi[dk], decay, smem_k[64 + dk], delta);
            s_hi[dk] = s_new;
            if (ck_vh != nullptr) {
                ck_vh[(64 + dk) * 128 + dv] = s_new;
            }
            out_v += s_new * smem_q[64 + dk];
        }

        float o_sq = warp_sum(out_v * out_v);
        if (lane == 0) smem_red[warp_id] = o_sq;
        __syncthreads();
        if (dv == 0) {
            float o_tot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            smem_gate[2] = ptx_rsqrt(o_tot * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();

        float z_val = zba_buf[vh * 128 + dv];
        float gate_act = use_sigmoid_gate ? ptx_sigmoid(z_val) : ptx_silu(z_val);
        gdn_out_batch[static_cast<size_t>(b) * 6144u + vh * 128 + dv] = out_v * smem_gate[2] * nw_dv * gate_act;
        __syncthreads();
    }

    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        S_vh[dk * 128 + dv] = smem_S[dk][dv];
    }
    #pragma unroll
    for (int dk = 0; dk < 64; ++dk) {
        S_vh[(64 + dk) * 128 + dv] = s_hi[dk];
    }
    pdl_trigger();
}

__device__ __forceinline__ void accum_q4_group32_smem9_b2(
    uint4 pk,
    float sc,
    float bi,
    const float4* grp0,
    const float4* grp1,
    float* acc) {
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    #pragma unroll
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        const uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
        const float q0 = static_cast<float>(w & 0xFu);
        const float q1 = static_cast<float>((w >> 4) & 0xFu);
        const float q2 = static_cast<float>((w >> 8) & 0xFu);
        const float q3 = static_cast<float>((w >> 12) & 0xFu);
        const float q4 = static_cast<float>((w >> 16) & 0xFu);
        const float q5 = static_cast<float>((w >> 20) & 0xFu);
        const float q6 = static_cast<float>((w >> 24) & 0xFu);
        const float q7 = static_cast<float>((w >> 28) & 0xFu);

        const float4 x00 = grp0[w_idx * 2];
        const float4 x01 = grp0[w_idx * 2 + 1];
        a00 = __fmaf_rn(q0, x00.x, a00);
        a01 = __fmaf_rn(q1, x00.y, a01);
        a02 = __fmaf_rn(q2, x00.z, a02);
        a03 = __fmaf_rn(q3, x00.w, a03);
        a00 = __fmaf_rn(q4, x01.x, a00);
        a01 = __fmaf_rn(q5, x01.y, a01);
        a02 = __fmaf_rn(q6, x01.z, a02);
        a03 = __fmaf_rn(q7, x01.w, a03);

        const float4 x10 = grp1[w_idx * 2];
        const float4 x11 = grp1[w_idx * 2 + 1];
        a10 = __fmaf_rn(q0, x10.x, a10);
        a11 = __fmaf_rn(q1, x10.y, a11);
        a12 = __fmaf_rn(q2, x10.z, a12);
        a13 = __fmaf_rn(q3, x10.w, a13);
        a10 = __fmaf_rn(q4, x11.x, a10);
        a11 = __fmaf_rn(q5, x11.y, a11);
        a12 = __fmaf_rn(q6, x11.z, a12);
        a13 = __fmaf_rn(q7, x11.w, a13);
    }
    acc[0] += __fmaf_rn((a00 + a01) + (a02 + a03), sc, bi * grp0[8].x);
    acc[1] += __fmaf_rn((a10 + a11) + (a12 + a13), sc, bi * grp1[8].x);
}

// `0-ULP` `2`-CTAs/SM `B = 2` Q4 GEMV for `cols != 2560` (`out_proj [2560, 6144]`, `o_proj [2560, 4096]`, `ple.kv_proj`)
// Grid: `(ceil(rows / 8), 1)` = `320` CTAs across `110` SMs, Block: `256` (`27,648 B <= 31,744 B` SMEM -> `2` CTAs/SM!)
extern "C" __global__ void q38_q4_gemv_b2(
    const uint4* __restrict__ w_u128,      // [rows, cols/32]
    const uint32_t* __restrict__ sc_u32,   // [rows, cols/64]
    const uint32_t* __restrict__ bi_u32,   // [rows, cols/64]
    const float4* x4_batch,                // [2, cols/4]
    float* y_batch,                        // [2, rows]
    int32_t rows,
    int32_t cols,
    int32_t post_mode) {
    __shared__ float4 smem_x9[2 * 96 * 9]; // `27,648` B <= `31,744` B (`2` CTAs/SM under `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int num_groups = cols >> 5;
    const int num_x4 = cols >> 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint4* rw = (row < rows) ? (w_u128 + static_cast<size_t>(row) * num_groups) : nullptr;
    const uint32_t* rsc = (row < rows) ? (sc_u32 + static_cast<size_t>(row) * (num_groups >> 1)) : nullptr;
    const uint32_t* rbi = (row < rows) ? (bi_u32 + static_cast<size_t>(row) * (num_groups >> 1)) : nullptr;

    pdl_wait();
    for (int g_base = 0; g_base < num_groups; g_base += 96) {
        const int tile_g = ((num_groups - g_base) < 96) ? (num_groups - g_base) : 96;
        stage_x_groups_smem9(x4_batch + (g_base * 8), smem_x9, tile_g, tid, 256);
        stage_x_groups_smem9(x4_batch + num_x4 + (g_base * 8), smem_x9 + 96 * 9, tile_g, tid, 256);
        __syncthreads();

        if (row < rows) {
            float a[2] = {acc0, acc1};
            for (int g = lane; g < tile_g; g += 32) {
                const int gg = g_base + g;
                uint4 pk = rw[gg];
                float sc = load_bf16_from_u32_array(rsc, gg);
                float bi = load_bf16_from_u32_array(rbi, gg);
                accum_q4_group32_smem9_b2(pk, sc, bi, smem_x9 + g * 9, smem_x9 + (96 + g) * 9, a);
            }
            acc0 = a[0];
            acc1 = a[1];
        }
        __syncthreads();
    }

    if (row < rows) {
        float v0 = warp_sum(acc0);
        float v1 = warp_sum(acc1);
        if (lane == 0) {
            if (post_mode == 1) {
                v0 = ptx_silu(v0 * 0.25f);
                v1 = ptx_silu(v1 * 0.25f);
            } else if (post_mode == 2) {
                v0 = ptx_sigmoid(v0);
                v1 = ptx_sigmoid(v1);
            }
            y_batch[row] = v0;
            y_batch[rows + row] = v1;
        }
    }
    pdl_trigger();
}

// `0-ULP` `B = 2` Fused `hc_down_inj_10k_b2` (`Grid (81, 1)` across `110` SMs, `Block 256`, only `2` 160-group tiles!)
extern "C" __global__ void q38_hc_down_inj_10k_b2(
    const uint4* __restrict__ down_w,     // [320, 320]
    const uint32_t* __restrict__ down_sc, // [320, 160]
    const uint32_t* __restrict__ down_bi, // [320, 160]
    const uint4* __restrict__ inj_w,      // [4, 320] or nullptr
    const uint32_t* __restrict__ inj_sc,  // [4, 160] or nullptr
    const uint32_t* __restrict__ inj_bi,  // [4, 160] or nullptr
    const float4* hc_normed4_batch,       // [2, 2560]
    float* hc_low_batch,                  // [2, 320]
    float* hc_inj4_batch,                 // [2, 4]
    int32_t has_inject) {
    __shared__ float4 smem_n9[2 * 160 * 9]; // `46,080` B SMEM
    __shared__ float smem_pair[2][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_local = warp_id >> 1;    // `2` warps collaborate per row (`4` rows/CTA -> `81` CTAs!)
    const int half_id = warp_id & 1;
    const int row = blockIdx.x * 4 + row_local;
    const int max_rows = has_inject ? 324 : 320;

    float part[2] = {0.0f, 0.0f};
    const uint4* rw = nullptr;
    const uint32_t* rsc = nullptr;
    const uint32_t* rbi = nullptr;
    if (row < max_rows) {
        rw = (row < 320) ? (down_w + static_cast<size_t>(row) * 320u) : (inj_w + static_cast<size_t>(row - 320) * 320u);
        rsc = (row < 320) ? (down_sc + static_cast<size_t>(row) * 160u) : (inj_sc + static_cast<size_t>(row - 320) * 160u);
        rbi = (row < 320) ? (down_bi + static_cast<size_t>(row) * 160u) : (inj_bi + static_cast<size_t>(row - 320) * 160u);
    }

    pdl_wait();
    // Tile 0: `g = 0..159`
    stage_x_groups_smem9(hc_normed4_batch, smem_n9, 160, tid, 256);
    stage_x_groups_smem9(hc_normed4_batch + 2560u, smem_n9 + 160 * 9, 160, tid, 256);
    __syncthreads();
    if (row < max_rows) {
        for (int g = half_id * 32 + lane; g < 160; g += 64) {
            uint4 pk = rw[g];
            float sc = load_bf16_from_u32_array(rsc, g);
            float bi = load_bf16_from_u32_array(rbi, g);
            accum_q4_group32_smem9_b2(pk, sc, bi, smem_n9 + g * 9, smem_n9 + (160 + g) * 9, part);
        }
    }
    __syncthreads();

    // Tile 1: `g = 160..319` (`half_id == 0` starts at `192 + lane`, `half_id == 1` starts at `160 + lane` -> exact `0-ULP` order!)
    stage_x_groups_smem9(hc_normed4_batch + 1280u, smem_n9, 160, tid, 256);
    stage_x_groups_smem9(hc_normed4_batch + 2560u + 1280u, smem_n9 + 160 * 9, 160, tid, 256);
    __syncthreads();
    if (row < max_rows) {
        const int g_first = (half_id == 0) ? (32 + lane) : lane;
        for (int g_rel = g_first; g_rel < 160; g_rel += 64) {
            const int g = 160 + g_rel;
            uint4 pk = rw[g];
            float sc = load_bf16_from_u32_array(rsc, g);
            float bi = load_bf16_from_u32_array(rbi, g);
            accum_q4_group32_smem9_b2(pk, sc, bi, smem_n9 + g_rel * 9, smem_n9 + (160 + g_rel) * 9, part);
        }
        smem_pair[0][warp_id] = warp_sum(part[0]);
        smem_pair[1][warp_id] = warp_sum(part[1]);
    }
    __syncthreads();

    if (row < max_rows && half_id == 0 && lane == 0) {
        float v0 = smem_pair[0][warp_id] + smem_pair[0][warp_id + 1];
        float v1 = smem_pair[1][warp_id] + smem_pair[1][warp_id + 1];
        if (row < 320) {
            hc_low_batch[row] = ptx_silu(v0 * 0.25f);
            hc_low_batch[320u + row] = ptx_silu(v1 * 0.25f);
        } else {
            hc_inj4_batch[row - 320] = v0;
            hc_inj4_batch[4u + (row - 320)] = v1;
        }
    }
    pdl_trigger();
}

// `0-ULP` `6`-CTAs/SM (`48` warps/SM = `100%` occupancy!) `B = 2` `hc_up_mix4_b2` (`Grid (320, 1)`, `Block 256`)
extern "C" __global__ void q38_hc_up_mix4_b2(
    const uint4* __restrict__ up_w,       // [10240, 10]
    const uint32_t* __restrict__ up_sc,   // [10240, 5]
    const uint32_t* __restrict__ up_bi,   // [10240, 5]
    const float4* hc_low4_batch,          // [2, 80]
    const float* hc_normed_batch,         // [2, 10240]
    float* mixed_out_batch) {             // [2, 2560]
    __shared__ float4 smem_low9[2 * 10 * 9]; // `2,880` B SMEM -> `6` CTAs/SM = `48` warps/SM!

    const int tid = threadIdx.x;
    pdl_wait();
    stage_x_groups_smem9(hc_low4_batch, smem_low9, 10, tid, 256);
    stage_x_groups_smem9(hc_low4_batch + 80u, smem_low9 + 10 * 9, 10, tid, 256);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp_id;
    if (d < kD) {
        const int s = lane >> 3;
        const int sub_lane = lane & 7;
        const size_t row = static_cast<size_t>(s) * kD + static_cast<size_t>(d);
        const uint4* rw = up_w + row * 10u;
        const uint32_t* rsc = up_sc + row * 5u;
        const uint32_t* rbi = up_bi + row * 5u;

        float acc[2] = {0.0f, 0.0f};
        {
            const int g0 = sub_lane;
            uint4 pk0 = rw[g0];
            float sc0 = load_bf16_from_u32_array(rsc, g0);
            float bi0 = load_bf16_from_u32_array(rbi, g0);
            accum_q4_group32_smem9_b2(pk0, sc0, bi0, smem_low9 + g0 * 9, smem_low9 + (10 + g0) * 9, acc);
        }
        if (sub_lane < 2) {
            const int g1 = 8 + sub_lane;
            uint4 pk1 = rw[g1];
            float sc1 = load_bf16_from_u32_array(rsc, g1);
            float bi1 = load_bf16_from_u32_array(rbi, g1);
            accum_q4_group32_smem9_b2(pk1, sc1, bi1, smem_low9 + g1 * 9, smem_low9 + (10 + g1) * 9, acc);
        }

        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float a = acc[t];
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            float weighted = 0.0f;
            if (sub_lane == 0) {
                weighted = ptx_sigmoid(a) * hc_normed_batch[static_cast<size_t>(t) * kHcD + row];
            }
            weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 16);
            weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 8);
            if (lane == 0) {
                mixed_out_batch[static_cast<size_t>(t) * kD + d] = weighted * 0.25f;
            }
        }
    }
    pdl_trigger();
}

// All lanes of one warp evaluate a stored Q8 row. Reconstruct the BF16
// weight before the FP32 dot to match the independent packed-weight teacher.
// Eight lanes own a row. Each lane loads four adjacent code words, and
// keeps the four original FP32 accumulation chains separate until reduction.
__device__ __forceinline__ void q38_q8_row_dot(const uint4* w, const uint16_t* sc,
    const float4* x, int words, float (&acc)[4]) {
    for (int i = (threadIdx.x & 7) * 4; i < words; i += 32) {
        const uint4 codes = w[i / 4];
        const uint32_t parts[4] = {codes.x, codes.y, codes.z, codes.w};
        const uint16_t scale = sc[i / 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 q = q38_scaled_q8_word(parts[j], scale);
            const float4 v = x[i + j];
            acc[j] = fmaf(q.x, v.x, acc[j]);
            acc[j] = fmaf(q.y, v.y, acc[j]);
            acc[j] = fmaf(q.z, v.z, acc[j]);
            acc[j] = fmaf(q.w, v.w, acc[j]);
        }
    }
}

__device__ __forceinline__ float q38_q8_reduce_row(float (&acc)[4]) {
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] += __shfl_xor_sync(__activemask(), acc[j], mask, 8);
    }
    return (acc[0] + acc[2]) + (acc[1] + acc[3]);
}

// Each warp owns a row. Transpose uint2 loads inside the warp to retain the
// original sequence of FP32 FMAs in each lane, including the final partial tile.
template<bool HC, int Width = 0, int Tile = leansonic::verified::kQ38Q8ProjectTile1481>
__device__ __forceinline__ void q38_q8_project(const uint32_t* weights,
    const uint16_t* scales, const float4* input, float* output, float* inject, int rows, int cols, float4* x) {
    constexpr int tile = (Tile > 0) ? Tile : leansonic::verified::kQ38Q8ProjectTile1481;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int words = (Width ? Width : cols) / 4;
    pdl_wait();
    float acc = 0.f;
    for (int base = 0; base < words; base += tile) {
        const int n = min(tile, words - base);
        for (int i = threadIdx.x; i < n; i += 256)
            x[i] = input[static_cast<size_t>(blockIdx.y) * words + base + i];
        __syncthreads();
        if (row < rows) {
            const size_t offset = static_cast<size_t>(row) * words + base;
            const uint2* w = reinterpret_cast<const uint2*>(weights + offset);
            const uint16_t* sc = scales + offset / 8;
            for (int start = 0; start < n; start += 64) {
                const uint2 pair = start + 2 * lane < n ? w[start / 2 + lane] : make_uint2(0, 0);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int i = start + 32 * h + lane;
                    const int src = 16 * h + lane / 2;
                    const unsigned even = __shfl_sync(0xffffffffu, pair.x, src);
                    const unsigned odd = __shfl_sync(0xffffffffu, pair.y, src);
                    if (i < n) {
                        const float4 q = q38_scaled_q8_word((lane & 1) ? odd : even, sc[i / 8]);
                        const float4 v = x[i];
                        acc = fmaf(q.x, v.x, acc);
                        acc = fmaf(q.y, v.y, acc);
                        acc = fmaf(q.z, v.z, acc);
                        acc = fmaf(q.w, v.w, acc);
                    }
                }
            }
        }
        if (base + n < words) __syncthreads();
    }
    const float v = warp_sum(acc);
    if (row < rows && lane == 0) {
        if constexpr (HC) {
            if (row < 320) output[blockIdx.y * 320 + row] = ptx_silu(0.25f * v);
            else inject[blockIdx.y * 4 + row - 320] = v;
        } else output[static_cast<size_t>(blockIdx.y) * rows + row] = v;
    }
    pdl_trigger();
}

extern "C" __global__ void q38_dense_q8_gemv(const uint32_t* weights, const uint16_t* scales,
    const float4* input, float* output, int rows, int cols) {
    __shared__ float4 x[640];
    if (cols == 2560) q38_q8_project<false, 2560>(weights, scales, input, output, nullptr, rows, cols, x);
    else q38_q8_project<false>(weights, scales, input, output, nullptr, rows, cols, x);
}

// Keep the short-vector head's shared allocation small. Long projections
// can stage the entire activation without multiple CTA barriers.
extern "C" __global__ void q38_dense_q8_gemv_long(const uint32_t* weights, const uint16_t* scales,
    const float4* input, float* output, int rows, int cols) {
    __shared__ float4 x[2560];
    if (cols == 6144)
        q38_q8_project<false, 6144, 2560>(weights, scales, input, output, nullptr, rows, cols, x);
    else
        q38_q8_project<false, 10240, 2560>(weights, scales, input, output, nullptr, rows, cols, x);
}

// Four adjacent token rows share one group's codes, scales and reconstructed
// weights. Each token keeps the scalar lane-local and warp accumulation order.
extern "C" __global__ void q38_dense_q8_gemm_b4(
    const uint32_t* weights, const uint16_t* scales, const float4* input,
    float* output, int rows, int cols, int batch) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int token = blockIdx.y * 4;
    const int lane = threadIdx.x & 31;
    pdl_wait();
    if (row < rows) {
        const int words = cols / 4;
        const uint32_t* w = weights + static_cast<size_t>(row) * words;
        const uint16_t* sc = scales + static_cast<size_t>(row) * (cols / 32);
        float sums[4] = {};
        for (int i = lane; i < words; i += 32) {
            const float4 val = q38_scaled_q8_word(w[i], sc[i / 8]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (token + t < batch) {
                    const float4 v = input[static_cast<size_t>(token + t) * words + i];
                    float a = fmaf(val.x, v.x, sums[t]);
                    a = fmaf(val.y, v.y, a);
                    a = fmaf(val.z, v.z, a);
                    sums[t] = fmaf(val.w, v.w, a);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (token + t < batch) {
                const float v = warp_sum(sums[t]);
                if (lane == 0) output[static_cast<size_t>(token + t) * rows + row] = v;
            }
        }
    }
    pdl_trigger();
}

// The final mixer has 320 rows. Intermediate mixers append four linear injection rows.
extern "C" __global__ void q38_hc_q8_down_inject(
    const uint32_t* weights, const uint16_t* scales, const float4* normed,
    float* low, float* inject, int rows) {
    __shared__ float4 x[2560];
    q38_q8_project<true, 4 * kD, 2560>(weights, scales, normed, low, inject, rows, 4 * kD, x);
}

extern "C" __global__ void q38_hc_q8_up_mix(
    const uint32_t* weights, const uint16_t* scales, const float4* low,
    const float* normed, float* mixed) {
    __shared__ float4 x[80];
    const int tid = threadIdx.x, lane = tid & 31;
    const int d = blockIdx.x * 8 + tid / 32;
    pdl_wait();
    if (tid < 80) x[tid] = low[blockIdx.y * 80 + tid];
    __syncthreads();
    if (d < kD) {
        const int row = (lane / 8) * kD + d;
        float acc[4] = {};
        q38_q8_row_dot(reinterpret_cast<const uint4*>(weights) + row * 20,
                       scales + row * 10, x, 80, acc);
        const float dot = q38_q8_reduce_row(acc);
        float v = (lane & 7) == 0 ? ptx_sigmoid(dot) * normed[blockIdx.y * 4 * kD + row] : 0.f;
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        if (lane == 0) mixed[blockIdx.y * kD + d] = 0.25f * v;
    }
    pdl_trigger();
}

// Same grid and argument order as the scalar/batched Q4 embedding. The unused
// bias pointer allows a typed loader to choose the entry when it loads the table.
extern "C" __global__ void q38_embed_q8_hc4(
    const uint32_t* weights, const uint16_t* scales, const void*,
    const int32_t* tokens, float* out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    pdl_wait();
    if (d < kD) {
        const size_t offset = static_cast<size_t>(tokens[b]) * kD + d;
        const uint32_t word = weights[offset / 4];
        const int code = static_cast<int8_t>(word >> (8 * (d & 3)));
        const float value = static_cast<float>(code) * bf16_to_f32(scales[offset / 32]);
        uint16_t rounded;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
        #pragma unroll
        for (int stream = 0; stream < 4; ++stream)
            out[(static_cast<size_t>(b) * 4 + stream) * kD + d] = bf16_to_f32(rounded);
    }
    pdl_trigger();
}

#ifndef __CUDACC_RTC__
#include "qwen38_prefill_sm120.cu"
#include "qwen38_qsa_sm120.cu"
#include "qwen38_gdn_wy_sm120.cu"
#include "qwen38_loop_sm120.cu"
#endif

// ============================================================================
// Issue #315: Certified Proxy Greedy LM Head (`cert_head_*` entry points)
// ============================================================================
#include "include/certified_head_sm120.cuh"

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_calibrate_nvfp4(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const float* chan_scale,
    uint4* out_proxy_w_u128,
    uint32_t* out_proxy_sc_u32,
    float* out_row_scale,
    float2* out_bounds,
    int32_t vocab,
    int32_t cols,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_calibrate_nvfp4_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, chan_scale,
        out_proxy_w_u128, out_proxy_sc_u32, out_row_scale, out_bounds,
        vocab, cols, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_prep_act_nvfp4(
    int32_t act_mode,
    const void* x_ptr,
    const void* x_sc_ptr,
    const float* inv_chan_scale,
    uint2* out_x_codes_u64,
    uint2* out_x_sc_u64,
    float* out_x_gs,
    float2* out_nu_delta,
    uint64_t* proxy_best_u64,
    int32_t* suspect_count,
    int32_t* retired_ctas,
    int32_t M,
    int32_t cols,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prep_act_nvfp4_impl(
        act_mode, x_ptr, x_sc_ptr, inv_chan_scale,
        out_x_codes_u64, out_x_sc_u64, out_x_gs, out_nu_delta,
        proxy_best_u64, suspect_count, retired_ctas, M, cols, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 5) void cert_head_proxy_scan_mxf4(
    const uint4* proxy_w_u128,
    const uint32_t* proxy_sc_u32,
    const float* row_scale,
    const uint2* x_codes_u64,
    const uint2* x_sc_u64,
    const float* x_gs,
    float* out_hat_d,
    uint64_t* proxy_best_u64,
    int32_t vocab,
    int32_t vocab_stride,
    int32_t cols,
    int32_t M,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_proxy_scan_mxf4_impl(
        proxy_w_u128, proxy_sc_u32, row_scale,
        x_codes_u64, x_sc_u64, x_gs, out_hat_d, proxy_best_u64,
        vocab, vocab_stride, cols, M, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_seed_cutoff(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const uint64_t* proxy_best_u64,
    int32_t* out_seed_base,
    float* out_tau,
    uint64_t* out_final_best_u64,
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_seed_cutoff_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        proxy_best_u64, out_seed_base, out_tau, out_final_best_u64,
        vocab, cols, softcap, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 6) void cert_head_prune_ballot(
    const float* hat_d_buf,
    const float2* bounds,
    const float2* nu_delta,
    const float* tau_buf,
    const int32_t* seed_base,
    int32_t* suspect_rows,
    int32_t* suspect_count,
    int32_t vocab,
    int32_t vocab_stride,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_prune_ballot_impl(
        hat_d_buf, bounds, nu_delta, tau_buf, seed_base,
        suspect_rows, suspect_count, vocab, vocab_stride, fault_mode);
    pdl_trigger();
}

extern "C" __global__ __launch_bounds__(256, 2) void cert_head_exact_verify(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const int32_t* suspect_rows,
    const int32_t* suspect_count,
    uint64_t* final_best_u64,
    int32_t* retired_ctas,
    int32_t* out_tokens,
    int32_t* pos_ptr,
    int32_t pos_delta,
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    pdl_wait();
    leansonic::cert_head::cert_head_exact_verify_impl(
        mode, w_ptr, w_sc_ptr, w_bi_ptr, x_ptr, x_sc_ptr,
        suspect_rows, suspect_count, final_best_u64, retired_ctas,
        out_tokens, pos_ptr, pos_delta, vocab, cols, softcap, fault_mode);
    pdl_trigger();
}

// End-to-End Packed `uint32_t` Grammar Allow-Bitset Mask (`0-ULP` for allowed tokens, Issue #454)
// Grid: `(ceil(vocab_size / 256), 1, 1)`, Block: `256`.
// Reads `(vocab_size + 31) / 32` packed `uint32_t` allow bits (~31 KB for Qwen3.8 248K vocab, 32x smaller than `f32[vocab]`)
// and masks bit-0 tokens to `-INFINITY` while leaving bit-1 logits untouched (`0-ULP`).
extern "C" __global__ __launch_bounds__(256, 6) void q38_apply_bitset_mask_f32(
    float* __restrict__ logits,
    const uint32_t* __restrict__ allow_bitset,
    int32_t vocab_size) {
    pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vocab_size) {
        const uint32_t word = __ldg(allow_bitset + (idx >> 5));
        if (((word >> (idx & 31)) & 1u) == 0u) {
            logits[idx] = -__int_as_float(0x7f800000);
        }
    }
    pdl_trigger();
}

// ============================================================================
// Issue `#1713`: Single-Pass `M <= 16` (`grid_y = 1`) `0-ULP` Q4 / HyperConn GEMMs
// & Batched Multi-Slot PLE / GDN-Conv / HC-Commit Kernels (`C = 1 == C = 16` `0.000000 ULP`)
// ============================================================================

__device__ __forceinline__ void stage_x_groups_swz8_tile16_1713(
    const float4* __restrict__ x4_batch,
    size_t cols4,
    int b_base,
    int n_b,
    int g_start,
    int n_tile_groups,
    float4 (&smem_x)[leansonic::verified::kQ38MaxConcurrentSlots1713][leansonic::verified::kQ38Q4GemmB16TileGroups1713][8],
    float (&smem_sum)[leansonic::verified::kQ38MaxConcurrentSlots1713][leansonic::verified::kQ38Q4GemmB16TileGroups1713],
    int tid,
    int block_threads) {
    const int sub = tid & 7;
    const int g_loc = (tid >> 3) & 15;
    const int t_lane = tid >> 7;
    const int t_step = block_threads >> 7;
    for (int t = t_lane; t < n_b; t += t_step) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g_loc < n_tile_groups) {
            v = x4_batch[static_cast<size_t>(b_base + t) * cols4 + static_cast<size_t>(g_start + g_loc) * 8u + sub];
            smem_x[t][g_loc][sub ^ (g_loc & 7)] = v;
        }
        float s = (v.x + v.y) + (v.z + v.w);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (g_loc < n_tile_groups && sub == 0) {
            smem_sum[t][g_loc] = s;
        }
    }
}

// Single-pass `grid_y = ceil(b_count / 16) = 1` `0-ULP` Q4 GEMM (`33,792 B <= 48 KiB` static SMEM,
// full `64 KiB` L1 cache, `2x` fewer GDDR7 weight reads at `C = 16` vs `q38_q4_gemm_b8`).
extern "C" __global__ __launch_bounds__(512, 1) void q38_q4_gemm_b16_0ulp_1713(
    const uint4* __restrict__ w_u128,
    const uint32_t* __restrict__ sc_u32,
    const uint32_t* __restrict__ bi_u32,
    const float4* __restrict__ x4_batch,
    float* __restrict__ y_batch,
    int32_t rows,
    int32_t cols,
    int32_t b_count,
    int32_t post_mode) {
    constexpr int kMaxT = leansonic::verified::kQ38MaxConcurrentSlots1713;
    constexpr int kTileG = leansonic::verified::kQ38Q4GemmB16TileGroups1713;
    __shared__ float4 smem_x[kMaxT][kTileG][8];
    __shared__ float smem_sum[kMaxT][kTileG];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 32 + warp_id * 2;
    const int row1 = row0 + 1;
    const int b_base = blockIdx.y * kMaxT;
    const int n_b = ((b_count - b_base) < kMaxT) ? (b_count - b_base) : kMaxT;
    if (n_b <= 0) return;

    const int n_groups = cols >> 5;
    const size_t cols4 = static_cast<size_t>(cols >> 2);
    const size_t sc_stride_u32 = static_cast<size_t>(cols >> 6);

    pdl_wait();
    float acc0[kMaxT];
    float acc1[kMaxT];
    #pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int g_base = 0; g_base < n_groups; g_base += 32) {
        const int g = g_base + lane;
        uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
        float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
        if (g < n_groups) {
            if (row0 < rows) {
                pk0 = __ldg(w_u128 + static_cast<size_t>(row0) * n_groups + g);
                sc0 = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row0) * sc_stride_u32, g);
                bi0 = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row0) * sc_stride_u32, g);
            }
            if (row1 < rows) {
                pk1 = __ldg(w_u128 + static_cast<size_t>(row1) * n_groups + g);
                sc1 = load_bf16_from_u32_array(sc_u32 + static_cast<size_t>(row1) * sc_stride_u32, g);
                bi1 = load_bf16_from_u32_array(bi_u32 + static_cast<size_t>(row1) * sc_stride_u32, g);
            }
        }

        const int rem0 = n_groups - g_base;
        const int tile0 = (rem0 < kTileG) ? rem0 : kTileG;
        stage_x_groups_swz8_tile16_1713(x4_batch, cols4, b_base, n_b, g_base, tile0, smem_x, smem_sum, tid, 512);
        __syncthreads();

        if (lane < kTileG && g < n_groups) {
            const int swz = lane & 7;
            if (row0 < rows) {
                #pragma unroll
                for (int t = 0; t < kMaxT; ++t) {
                    if (t < n_b) {
                        acc0[t] += dot_q4_group32_swz8(pk0, sc0, bi0, smem_x[t][lane], swz, smem_sum[t][lane]);
                    }
                }
            }
            if (row1 < rows) {
                #pragma unroll
                for (int t = 0; t < kMaxT; ++t) {
                    if (t < n_b) {
                        acc1[t] += dot_q4_group32_swz8(pk1, sc1, bi1, smem_x[t][lane], swz, smem_sum[t][lane]);
                    }
                }
            }
        }
        __syncthreads();

        if (g_base + kTileG < n_groups) {
            const int rem1 = n_groups - (g_base + kTileG);
            const int tile1 = (rem1 < kTileG) ? rem1 : kTileG;
            stage_x_groups_swz8_tile16_1713(
                x4_batch, cols4, b_base, n_b, g_base + kTileG, tile1, smem_x, smem_sum, tid, 512);
            __syncthreads();

            if (lane >= kTileG && g < n_groups) {
                const int gl = lane - kTileG;
                const int swz = gl & 7;
                if (row0 < rows) {
                    #pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_b) {
                            acc0[t] += dot_q4_group32_swz8(pk0, sc0, bi0, smem_x[t][gl], swz, smem_sum[t][gl]);
                        }
                    }
                }
                if (row1 < rows) {
                    #pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_b) {
                            acc1[t] += dot_q4_group32_swz8(pk1, sc1, bi1, smem_x[t][gl], swz, smem_sum[t][gl]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (row0 < rows) {
        #pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_b) {
                float v = warp_sum(acc0[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(b_base + t) * rows + row0] = v;
                }
            }
        }
    }
    if (row1 < rows) {
        #pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_b) {
                float v = warp_sum(acc1[t]);
                if (lane == 0) {
                    if (post_mode == 1) v = ptx_silu(v * 0.25f);
                    else if (post_mode == 2) v = ptx_sigmoid(v);
                    y_batch[static_cast<size_t>(b_base + t) * rows + row1] = v;
                }
            }
        }
    }
    pdl_trigger();
}

// Single-pass `grid_y = ceil(b_count / 16) = 1` `0-ULP` HyperConn Down+Inject (`4x` fewer GDDR7 reads vs `b9`!).
extern "C" __global__ __launch_bounds__(256, 1) void q38_hc_down_inj_10k_b16_0ulp_1713(
    const uint4* __restrict__ down_w,
    const uint32_t* __restrict__ down_sc,
    const uint32_t* __restrict__ down_bi,
    const uint4* __restrict__ inj_w,
    const uint32_t* __restrict__ inj_sc,
    const uint32_t* __restrict__ inj_bi,
    const float4* __restrict__ hc_normed4_batch,
    float* __restrict__ hc_low_batch,
    float* __restrict__ hc_inj4_batch,
    int32_t b_count,
    int32_t has_inject) {
    constexpr int kMaxT = leansonic::verified::kQ38MaxConcurrentSlots1713;
    constexpr int kTileG = leansonic::verified::kQ38Q4GemmB16TileGroups1713;
    __shared__ float4 smem_x[kMaxT][kTileG][8];
    __shared__ float smem_sum[kMaxT][kTileG];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int max_rows = has_inject ? 324 : 320;
    const int b_base = blockIdx.y * kMaxT;
    const int n_b = ((b_count - b_base) < kMaxT) ? (b_count - b_base) : kMaxT;
    if (n_b <= 0) return;

    pdl_wait();
    float part_lo[kMaxT];
    float part_hi[kMaxT];
    #pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        part_lo[t] = 0.0f;
        part_hi[t] = 0.0f;
    }

    const uint4* rw = nullptr;
    const uint32_t* rsc = nullptr;
    const uint32_t* rbi = nullptr;
    if (row < max_rows) {
        rw = (row < 320) ? (down_w + static_cast<size_t>(row) * 320u) : (inj_w + static_cast<size_t>(row - 320) * 320u);
        rsc = (row < 320) ? (down_sc + static_cast<size_t>(row) * 160u) : (inj_sc + static_cast<size_t>(row - 320) * 160u);
        rbi = (row < 320) ? (down_bi + static_cast<size_t>(row) * 160u) : (inj_bi + static_cast<size_t>(row - 320) * 160u);
    }

    for (int g_base = 0; g_base < 320; g_base += 32) {
        const int g = g_base + lane;
        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
        float sc = 0.0f, bi = 0.0f;
        if (row < max_rows) {
            pk = __ldg(rw + g);
            sc = load_bf16_from_u32_array(rsc, g);
            bi = load_bf16_from_u32_array(rbi, g);
        }
        const bool is_even_blk = (((g_base >> 5) & 1) == 0);

        stage_x_groups_swz8_tile16_1713(hc_normed4_batch, 2560u, b_base, n_b, g_base, kTileG, smem_x, smem_sum, tid, 256);
        __syncthreads();

        if (row < max_rows && lane < kTileG) {
            const int swz = lane & 7;
            float* dst_p = is_even_blk ? part_lo : part_hi;
            #pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t < n_b) {
                    dst_p[t] += dot_q4_group32_swz8(pk, sc, bi, smem_x[t][lane], swz, smem_sum[t][lane]);
                }
            }
        }
        __syncthreads();

        stage_x_groups_swz8_tile16_1713(
            hc_normed4_batch, 2560u, b_base, n_b, g_base + kTileG, kTileG, smem_x, smem_sum, tid, 256);
        __syncthreads();

        if (row < max_rows && lane >= kTileG) {
            const int gl = lane - kTileG;
            const int swz = gl & 7;
            float* dst_p = is_even_blk ? part_lo : part_hi;
            #pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t < n_b) {
                    dst_p[t] += dot_q4_group32_swz8(pk, sc, bi, smem_x[t][gl], swz, smem_sum[t][gl]);
                }
            }
        }
        __syncthreads();
    }

    if (row < max_rows) {
        #pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_b) {
                const float v = warp_sum(part_lo[t]) + warp_sum(part_hi[t]);
                if (lane == 0) {
                    if (row < 320) {
                        hc_low_batch[static_cast<size_t>(b_base + t) * 320u + row] = ptx_silu(v * 0.25f);
                    } else {
                        hc_inj4_batch[static_cast<size_t>(b_base + t) * 4u + (row - 320)] = v;
                    }
                }
            }
        }
    }
    pdl_trigger();
}

// Single-pass `grid_y = ceil(b_count / 16) = 1` `0-ULP` HyperConn Up+Mix (`23,040 B <= 31,744 B` SMEM
// -> `2 CTAs/SM` inside `64 KiB` carveout, full `64 KiB` L1, `2x` fewer GDDR7 reads vs `b9`!).
extern "C" __global__ __launch_bounds__(256, 2) void q38_hc_up_mix4_b16_0ulp_1713(
    const uint4* __restrict__ up_w,
    const uint32_t* __restrict__ up_sc,
    const uint32_t* __restrict__ up_bi,
    const float4* __restrict__ hc_low4_batch,
    const float* __restrict__ hc_normed_batch,
    float* __restrict__ mixed_out_batch,
    int32_t b_count) {
    constexpr int kMaxT = leansonic::verified::kQ38MaxConcurrentSlots1713;
    __shared__ float4 smem_low9[kMaxT * 10 * 9];

    const int tid = threadIdx.x;
    const int b_base = blockIdx.y * kMaxT;
    const int n_b = ((b_count - b_base) < kMaxT) ? (b_count - b_base) : kMaxT;
    if (n_b <= 0) return;

    pdl_wait();
    for (int t = 0; t < n_b; ++t) {
        stage_x_groups_smem9(hc_low4_batch + static_cast<size_t>(b_base + t) * 80u, smem_low9 + t * 10 * 9, 10, tid);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + warp_id;
    if (d < kD) {
        const int s = lane >> 3;
        const int sub_lane = lane & 7;
        const size_t row = static_cast<size_t>(s) * kD + static_cast<size_t>(d);
        const uint4* rw = up_w + row * 10u;
        const uint32_t* rsc = up_sc + row * 5u;
        const uint32_t* rbi = up_bi + row * 5u;

        float acc[kMaxT];
        #pragma unroll
        for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

        {
            const int g0 = sub_lane;
            const uint4 pk0 = __ldg(rw + g0);
            const float sc0 = load_bf16_from_u32_array(rsc, g0);
            const float bi0 = load_bf16_from_u32_array(rbi, g0);
            #pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk0, sc0, bi0, smem_low9 + (t * 10 + g0) * 9);
                }
            }
        }
        if (sub_lane < 2) {
            const int g1 = 8 + sub_lane;
            const uint4 pk1 = __ldg(rw + g1);
            const float sc1 = load_bf16_from_u32_array(rsc, g1);
            const float bi1 = load_bf16_from_u32_array(rbi, g1);
            #pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
                if (t < n_b) {
                    acc[t] += dot_q4_group32_smem9(pk1, sc1, bi1, smem_low9 + (t * 10 + g1) * 9);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_b) {
                float a = acc[t];
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);

                float weighted = 0.0f;
                if (sub_lane == 0) {
                    weighted = ptx_sigmoid(a) * hc_normed_batch[static_cast<size_t>(b_base + t) * kHcD + row];
                }
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 16);
                weighted += __shfl_down_sync(0xFFFFFFFFu, weighted, 8);
                if (lane == 0) {
                    mixed_out_batch[static_cast<size_t>(b_base + t) * kD + d] = weighted * 0.25f;
                }
            }
        }
    }
    pdl_trigger();
}

// Batched Multi-Slot Layer-1 PLE Inject (`Grid (4, M)`, `Block 256`).
extern "C" __global__ __launch_bounds__(256, 4) void q38_ple_inject_multislot_1713(
    float* hc_batch,
    const float* ple_kv_batch,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_query_w,
    const float* __restrict__ norm_conv_w,
    const float4* __restrict__ conv_w4,
    const int32_t* __restrict__ active_slots,
    uint64_t* const __restrict__ slot_ple_hist9_ptrs,
    const uint64_t* __restrict__ slot_pos_ptrs) {
    __shared__ float smem_a[8];
    __shared__ float smem_b[8];
    __shared__ float smem_c[8];
    __shared__ float smem_scalars[4];

    const int s = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* nk_s = norm_key_w + s * kD;
    const float* nq_s = norm_query_w + s * kD;
    const float* nc_s = norm_conv_w + s * kD;
    const float4* cw_s = conv_w4 + s * kD;

    pdl_wait();
    const int slot = active_slots[r];
    const int pos = *reinterpret_cast<const int32_t*>(slot_pos_ptrs[slot]);
    float* ple_hist9 = reinterpret_cast<float*>(slot_ple_hist9_ptrs[slot]);
    float* hc_s = hc_batch + static_cast<size_t>(r) * kHcD + s * kD;
    const float* kv_base = ple_kv_batch + static_cast<size_t>(r) * (kHcD + kD);
    const float* kr_s = kv_base + s * kD;
    const float* val_raw = kv_base + kHcD;

    float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        float kv = kr_s[d];
        float qv = hc_s[d];
        float vv = val_raw[d];
        sq_k += kv * kv;
        sq_q += qv * qv;
        sq_v += vv * vv;
    }
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    sq_v = warp_sum(sq_v);
    if (lane == 0) {
        smem_a[warp_id] = sq_k;
        smem_b[warp_id] = sq_q;
        smem_c[warp_id] = sq_v;
    }
    __syncthreads();
    if (warp_id == 0) {
        float tk = (lane < 8) ? smem_a[lane] : 0.0f;
        float tq = (lane < 8) ? smem_b[lane] : 0.0f;
        float tv = (lane < 8) ? smem_c[lane] : 0.0f;
        tk = warp_sum(tk);
        tq = warp_sum(tq);
        tv = warp_sum(tv);
        if (lane == 0) {
            smem_scalars[0] = ptx_rsqrt(tk * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[1] = ptx_rsqrt(tq * (1.0f / 2560.0f) + 1e-6f);
            smem_scalars[3] = tv * (1.0f / 2560.0f);
        }
    }
    __syncthreads();

    const float inv_k = smem_scalars[0];
    const float inv_q = smem_scalars[1];
    float dot = 0.0f;
    for (int d = tid; d < kD; d += 256) {
        float kn = kr_s[d] * inv_k * nk_s[d];
        float qn = hc_s[d] * inv_q * nq_s[d];
        dot += kn * qn;
    }
    dot = warp_sum(dot);
    if (lane == 0) smem_a[warp_id] = dot;
    __syncthreads();
    if (warp_id == 0) {
        float td = (lane < 8) ? smem_a[lane] : 0.0f;
        td = warp_sum(td);
        if (lane == 0) {
            float g = td * 0.01976423537605237f;
            float g_abs = fabsf(g);
            float g_clamp = (g_abs < 1e-6f) ? 1e-6f : g_abs;
            float signed_sqrt = (g > 0.0f) ? ptx_sqrt(g_clamp) : ((g < 0.0f) ? -ptx_sqrt(g_clamp) : 0.0f);
            float sig = ptx_sigmoid(signed_sqrt);
            smem_scalars[2] = sig;
            smem_scalars[3] = ptx_rsqrt(sig * sig * smem_scalars[3] + 1e-6f);
        }
    }
    __syncthreads();

    const float sig_g = smem_scalars[2];
    const float inv_gv = smem_scalars[3];
    const int s_m9 = pos % 9;
    const int s_m6 = (pos + 3) % 9;
    const int s_m3 = (pos + 6) % 9;

    for (int d = tid; d < kD; d += 256) {
        const int ch = s * kD + d;
        float gv = sig_g * val_raw[d];
        float gvn = gv * inv_gv * nc_s[d];

        float x_m9 = ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch];
        float x_m6 = ple_hist9[static_cast<size_t>(s_m6) * kHcD + ch];
        float x_m3 = ple_hist9[static_cast<size_t>(s_m3) * kHcD + ch];
        ple_hist9[static_cast<size_t>(s_m9) * kHcD + ch] = gvn;

        float4 cw = cw_s[d];
        float c_out = ptx_silu(cw.x * x_m9 + cw.y * x_m6 + cw.z * x_m3 + cw.w * gvn);
        hc_s[d] += gv + c_out;
    }
    pdl_trigger();
}

// Batched Multi-Slot GDN Conv4+SiLU (`Grid (40, M)`, `Block 256`).
extern "C" __global__ __launch_bounds__(256, 6) void q38_gdn_conv_silu_multislot_1713(
    const float* gdn_in_batch,
    const float4* __restrict__ conv_w4,
    const int32_t* __restrict__ active_slots,
    uint64_t* const __restrict__ layer_conv_hist3_ptrs,
    float* qkv_conv_batch) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    float4 w = (c < kHcD) ? conv_w4[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    if (c < kHcD) {
        const int slot = active_slots[r];
        float* conv_hist3 = reinterpret_cast<float*>(layer_conv_hist3_ptrs[slot]);
        float* h = conv_hist3 + c * 3;
        float h0 = h[0], h1 = h[1], h2 = h[2];
        float x = gdn_in_batch[static_cast<size_t>(r) * 16480u + c];
        h[0] = h1;
        h[1] = h2;
        h[2] = x;
        qkv_conv_batch[static_cast<size_t>(r) * kHcD + c] =
            ptx_silu(w.x * h0 + w.y * h1 + w.z * h2 + w.w * x);
    }
    pdl_trigger();
}

// Batched Multi-Slot Post-Layer-47 `d_hc` Save + Per-Slot `*d_pos += 1` (`Grid (10, M)`, `Block 256`).
extern "C" __global__ __launch_bounds__(256, 6) void q38_commit_hc_and_inc_pos_multislot_1713(
    const float4* __restrict__ src_hc4_batch,
    const int32_t* __restrict__ active_slots,
    uint64_t* const __restrict__ slot_hc4_ptrs,
    uint64_t* const __restrict__ slot_pos_ptrs) {
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    pdl_wait();
    const int slot = active_slots[r];
    if (i4 < (kHcD / 4)) {
        float4* dst = reinterpret_cast<float4*>(slot_hc4_ptrs[slot]);
        dst[i4] = src_hc4_batch[static_cast<size_t>(r) * (kHcD / 4) + i4];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int32_t* pos_p = reinterpret_cast<int32_t*>(slot_pos_ptrs[slot]);
        *pos_p += 1;
    }
    pdl_trigger();
}
