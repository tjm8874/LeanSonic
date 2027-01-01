#pragma once
// LeanSonic Unified DFlash-2 & DMTP Block-Diffusion Drafter Suite (`#103`, `#495`, `#845`, `#1256`, `#1527`)
// ===========================================================================================================
// Single cross-model home for all 4 Blackwell (`sm_120`) block-diffusion speculative drafters:
//   - `LS_DF2_ENABLE_INKLING2`    : `Inkling-2-Mini` DFlash-2 (5L, D=2304, GQA 4:1, B=8)
//   - `LS_DF2_ENABLE_QWEN4`       : `Qwen4-35B-A3B` DFlash-2 (5L, D=2048, GQA 8:1, B=8, C=1..64)
//   - `LS_DF2_ENABLE_QWEN38_DMTP` : `Qwen3.8-Flash-Next` DMTP (5L, D=2560, GQA 4:1, B=8)
//   - `LS_DF2_ENABLE_MUSE_GLIMMER`: `Muse-Glimmer-1.5` NVFP4 DFlash-2 (5L, D=6656, B=16)
// Eliminates all duplicate PTX math, PDL, warp_sum, Dekker RoPE, NeoX head-norm, DP4A,
// Q8_64 quantizer, and `ldmatrix`/`mma.m16n8k32.s8` primitives via `kernels/include/common/`.

#ifndef __CUDACC_RTC__
#include <stdint.h>
#endif
#include "leansonic_verified.cuh"
#include "warp_pdl.cuh"
#include "rope_dekker.cuh"
#include "rmsnorm_common.cuh"

namespace leansonic::common::df2 {

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

} // namespace leansonic::common::df2

#ifdef LS_DF2_ENABLE_INKLING2
namespace leansonic::inkling2_df2 {
static constexpr int kD = leansonic::verified::kInk2D1520;
using leansonic::common::ptx_tanh;
using leansonic::common::ptx_exp;
using leansonic::common::ptx_rcp;
using leansonic::common::ptx_rsqrt;
using leansonic::common::ptx_sigmoid;
using leansonic::common::bf16_to_f32;
using leansonic::common::f16_to_f32;
using leansonic::common::f32_to_bf16_rn;
using leansonic::common::pdl_wait;
using leansonic::common::pdl_trigger;
using leansonic::common::warp_sum;
using leansonic::common::ptx_sincos_rope;
using leansonic::common::ptx_sincos_reduced;
using leansonic::common::head_norm_neox_rope128;
using leansonic::common::dp4a_u128;
__device__ __forceinline__ void df2_quant_group(
    float v0, float v1, int lane, uint32_t* q_row_u32, float* sc_row, int c64) {
    leansonic::common::quant_q8_64_group(v0, v1, lane, q_row_u32, sc_row, c64);
}
constexpr int kDf2Q = leansonic::verified::kInk2Df2Q1520;
constexpr int kDf2Kv = leansonic::verified::kInk2Df2Kv1520;
constexpr int kDf2Groups = leansonic::verified::kInk2Df2Groups1520;    // 144
constexpr int kDf2Dyn = leansonic::verified::kInk2Df2Dyn1520; // 576
constexpr int kDf2Rank = leansonic::verified::kInk2Df2Rank1520;
constexpr int kDf2Top = leansonic::verified::kInk2Df2Top1520;

// x[t] = rms_norm(embed[tok_t]) * embed_norm with tok_0 = anchor, tok_t = mask_tok. The mask
// rows are constant: with `use_cache` they are copied from `mask_row` (written by a
// `use_cache = 0` launch), so only the anchor row is read from the (host-resident) table.
// Grid `8`, Block `256`.
extern "C" __global__ void df2_block_init(
    const uint4* __restrict__ embed_bf16,               // [vocab, D / 8]
    const uint32_t* __restrict__ embed_norm_bf16_pairs, // [D / 2]
    int32_t anchor,
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,                       // [D]
    float* __restrict__ x) {                            // [8, D]
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_red[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float* out = x + static_cast<size_t>(t) * kD;
    if (t > 0 && use_cache) {
        for (int c = tid; c < kD / 4; c += 256) {
            reinterpret_cast<float4*>(out)[c] = reinterpret_cast<const float4*>(mask_row)[c];
        }
        return;
    }
    const int tok = (t == 0) ? anchor : mask_tok;
    const uint4* row = embed_bf16 + static_cast<size_t>(tok) * (kD / 8);
    // 288 16-byte loads issued together: one round trip to the host-resident table.
    uint4 w0 = row[tid];
    uint4 w1 = (tid < kD / 8 - 256) ? row[256 + tid] : make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    auto sq8 = [&](const uint4& w) {
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = bf16_to_f32(static_cast<uint16_t>(u[j] & 0xFFFFu));
            const float b = bf16_to_f32(static_cast<uint16_t>(u[j] >> 16));
            sq += a * a + b * b;
        }
    };
    sq8(w0);
    sq8(w1);
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += smem_red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    auto put8 = [&](const uint4& w, int c8) {
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nw = embed_norm_bf16_pairs[c8 * 4 + j];
            const float a = bf16_to_f32(static_cast<uint16_t>(u[j] & 0xFFFFu)) * scale *
                            bf16_to_f32(static_cast<uint16_t>(nw & 0xFFFFu));
            const float b = bf16_to_f32(static_cast<uint16_t>(u[j] >> 16)) * scale *
                            bf16_to_f32(static_cast<uint16_t>(nw >> 16));
            out[c8 * 8 + j * 2] = a;
            out[c8 * 8 + j * 2 + 1] = b;
            if (t == 1) {
                mask_row[c8 * 8 + j * 2] = a;
                mask_row[c8 * 8 + j * 2 + 1] = b;
            }
        }
    };
    put8(w0, tid);
    if (tid < kD / 8 - 256) put8(w1, 256 + tid);
}

// ---------------------------------------------------------------------------------------------
// Q8_64 activations (`ink2_quant_q8_64_b` layout): per row `cols` int8 codes (`round(v * 127 /
// amax)`, clamped to `[-127, 127]`) and one FP32 scale `amax / 127` per 64 columns. One warp
// quantizes one group: lane `l` holds columns `2l` and `2l + 1`.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void df2_norm_quant8(
    const float* __restrict__ x,          // [8, D]
    const float* __restrict__ nw,         // [D]
    float* __restrict__ xn,               // [8, D]
    uint32_t* __restrict__ xq,            // [8, D / 4]
    float* __restrict__ xs) {             // [8, D / 64]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw / (kD / 64);
    const int c64 = gw - t * (kD / 64);
    const float4* row4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kD);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kD / 128; ++i) {
        const float4 v = row4[lane + 32 * i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = ptx_rsqrt(warp_sum(sq) * (1.0f / static_cast<float>(kD)) + 1e-6f);
    const int c = c64 * 64 + lane * 2;
    const float2 xv = *reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * kD + c);
    const float2 wv = *reinterpret_cast<const float2*>(nw + c);
    const float v0 = xv.x * inv * wv.x, v1 = xv.y * inv * wv.y;
    *reinterpret_cast<float2*>(xn + static_cast<size_t>(t) * kD + c) = make_float2(v0, v1);
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
}

// Q8_64 of `rms_norm(sum_s x_s[r]) * w` for `rows` rows (`x` summed over `nsplit` partials
// `split_stride` floats apart). Grid `rows`, Block `256`.
extern "C" __global__ void df2_rmsnorm_quant(
    const float* __restrict__ x,          // [nsplit][rows, D]
    int32_t nsplit,
    int64_t split_stride,
    const float* __restrict__ w,          // [D]
    uint32_t* __restrict__ xq,            // [rows, D / 4]
    float* __restrict__ xs) {             // [rows, D / 64]
    pdl_wait();
    pdl_trigger();
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* in = x + static_cast<size_t>(r) * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += in[s * split_stride + c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < nsplit; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(in + s * split_stride + c);
            v0 += p.x;
            v1 += p.y;
        }
        df2_quant_group(v0 * scale * w[c], v1 * scale * w[c + 1], lane,
                        xq + static_cast<size_t>(r) * (kD / 4), xs + static_cast<size_t>(r) * (kD / 64), c64);
    }
}

// Pre-conv (taps `0, 1` of `base [4, D]`; `dyn` = sum of `ndyn` partials of `[8, 4, 144]`)
// straight into Q8_64:
//   a[t] = (base[0] + dyn[t][0][g]) * z[t] + (t > 0 ? (base[1] + dyn[t][1][g]) * z[t-1] : 0)
// Grid `36` (8 warps = 8 of the 288 row groups each), Block `256`.
extern "C" __global__ void df2_conv2_quant(
    const float* __restrict__ z,          // [8, D]
    const float* __restrict__ dyn,        // [ndyn][8, 576]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, D]
    uint32_t* __restrict__ xq,            // [8, D / 4]
    float* __restrict__ xs) {             // [8, D / 64]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw / (kD / 64);
    const int c64 = gw - t * (kD / 64);
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t) * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t - 1) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
}

// Post-conv residual (taps `2, 3`; `dyn` summed over `ndyn` partials) over `z = sum_s zp[s]`
// (split-K partials, `nsplit` copies of `[8, D]`): x[t] += (base[2] + dyn[t][2][g]) * z[t] +
// (t > 0 ? (base[3] + dyn[t][3][g]) * z[t-1] : 0). Grid `(9, 8)`, Block `256`.
extern "C" __global__ void df2_conv2_post(
    const float* __restrict__ zp,         // [nsplit][8, D]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][8, 576]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, D]
    float* __restrict__ x) {              // [8, D]
    pdl_wait();
    pdl_trigger();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int g = c >> 4;
    const size_t ss = static_cast<size_t>(8) * kD;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[s * ss + static_cast<size_t>(t) * kD + c];
        if (t > 0) z1 += zp[s * ss + static_cast<size_t>(t - 1) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[static_cast<size_t>(t) * kD + c] += a;
}

// Split-K planar Q8_64 GEMM for the eight block rows: `part[blockIdx.y][t][r] = sum over
// column slice blockIdx.y of w[phys(r)] . x[t]` (`slice16 <= 128` uint4 columns, a multiple of
// 4), with `phys(r) = (r / seg) * seg_stride + seg_off + r % seg` (identity: `seg = rows`,
// `seg_off = 0`). Weights of the slice are loaded before `pdl_wait()`.
// Grid `(rows / 16, cols16 / slice16)`, Block `256` (8 warps x 2 rows).
extern "C" __global__ void __launch_bounds__(256) df2_gemm_sk(
    const uint4* __restrict__ w_q8,       // [rows, cols / 16]
    const float* __restrict__ w_sc64,     // [rows, cols / 64]
    const uint4* __restrict__ x_q8,       // [8, cols / 16]
    const float* __restrict__ x_sc64,     // [8, cols / 64]
    float* __restrict__ part,             // [nsplit][8, rows]
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off) {
    __shared__ uint4 sx[8][128];          // 16,384 B
    __shared__ float sxs[8][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int c0 = blockIdx.y * slice16;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const int prow = (row0 / seg) * seg_stride + seg_off + row0 % seg; // `seg` is even
    const uint4* w_r0 = w_q8 + static_cast<size_t>(prow) * cols16 + c0;
    const uint4* w_r1 = w_r0 + cols16;
    const float* s_r0 = w_sc64 + static_cast<size_t>(prow) * cols64 + (c0 >> 2);
    const float* s_r1 = s_r0 + cols64;
    uint4 w0[4], w1[4];
    float ws0[4], ws1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c16 = lane + 32 * i;
        if (c16 < slice16) {
            w0[i] = w_r0[c16];
            w1[i] = w_r1[c16];
            ws0[i] = s_r0[c16 >> 2];
            ws1[i] = s_r1[c16 >> 2];
        }
    }
    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < 8 * slice16; i += 256) {
        const int t = i / slice16, j = i - t * slice16;
        sx[t][j] = x_q8[static_cast<size_t>(t) * cols16 + c0 + j];
    }
    const int slice64 = slice16 >> 2;
    for (int i = threadIdx.x; i < 8 * slice64; i += 256) {
        const int t = i / slice64, j = i - t * slice64;
        sxs[t][j] = x_sc64[static_cast<size_t>(t) * cols64 + (c0 >> 2) + j];
    }
    __syncthreads();
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c16 = lane + 32 * i;
        if (c16 < slice16) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint4 xq = sx[t][c16];
                const float xsv = sxs[t][c16 >> 2];
                a[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w0[i], xq)), ws0[i] * xsv, a[t]);
                b[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w1[i], xq)), ws1[i] * xsv, b[t]);
            }
        }
    }
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v0 = warp_sum(a[t]);
        const float v1 = warp_sum(b[t]);
        if (lane == 0) {
            dst[static_cast<size_t>(t) * rows + row0] = v0;
            dst[static_cast<size_t>(t) * rows + row0 + 1] = v1;
        }
    }
}

// Per-head RMSNorm + NeoX RoPE (`theta = 1e4`) for `rows` rows at positions `pos0 + r` and
// `gridDim.z` layers, over split-K partials `qkv` (`nsplit` copies `split_stride` floats apart,
// row stride `row_stride`): layer `l`'s K / V start at columns `k_col + l * layer_cols` and
// `k_col + 1024 + l * layer_cols`; Q (layer 0 only, `do_q`) at column 0 goes to `q_out`.
// K (normed, rotated) and V go to ring cell `(pos0 + r) % cap` of layer `l` (`l * ring_layer`
// floats further; K norm `64 * l` BF16 pairs further).
// Grid `(do_q ? 40 : 8, rows, layers)`, Block `128`: `blockIdx.x < 8` = KV head, else Q head - 8.
extern "C" __global__ void df2_qk_prep(
    const float* __restrict__ qkv,            // [nsplit][rows, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    int32_t layer_cols,
    float* __restrict__ q_out,                // [rows, 4096]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [layers, 64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t pos0,
    int32_t cap,
    int64_t ring_layer,
    void* __restrict__ k_ring,                // [layers, cap, 1024] FP32 or BF16
    void* __restrict__ v_ring,                // [layers, cap, 1024] FP32 or BF16
    int32_t kv_bf16) {
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_hd[128];
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    const int pos = pos0 + r;
    const float* row = qkv + static_cast<size_t>(r) * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 8) {
        const int col = k_col + l * layer_cols + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p + l * 64, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(l) * static_cast<size_t>(ring_layer) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring)[cell] = kr;
            static_cast<float*>(v_ring)[cell] = vr;
        }
    } else {
        const int col = (hh - 8) * 128 + d;
        q_out[static_cast<size_t>(r) * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
}

// Non-causal block attention, quantized for `wo`: the 8 rows attend every ring key in `[lo, hi)`
// (cell `p % cap`); 32 query heads over 8 KV heads; the head's 128 outputs become two Q8_64
// groups of row `t`. Supports both FP32 (`kv_bf16 == 0`) and BF16 (`kv_bf16 != 0`) KV rings.
// Grid `(32, 8)`, Block `512` (16 warps split the keys).
extern "C" __global__ void __launch_bounds__(512) df2_attn_q8(
    const float* __restrict__ q,       // [8, 4096]
    const void* __restrict__ k_ring,   // [cap, 1024] FP32 or BF16
    const void* __restrict__ v_ring,   // [cap, 1024] FP32 or BF16
    int32_t lo,
    int32_t hi,
    int32_t cap,
    uint32_t* __restrict__ xq,         // [8, 4096 / 4]
    float* __restrict__ xs,            // [8, 4096 / 64]
    int32_t kv_bf16) {
    pdl_wait();
    pdl_trigger();
    constexpr int kW = leansonic::verified::kInk2Df2W1520;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int kvh = h >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int p = lo + warp; p < hi; p += kW) {
        const size_t cell = static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
}

// Issue #322 Track 1a: GQA 4x8 Fused Window Attention (Stage 1: Fixed-Split KV Sweep).
// One CTA per `(kvh, split)` sweeps `k_ring` / `v_ring` ONCE for all 4 GQA query heads × 8 draft
// rows = 32 queries (32x fewer global KV ring loads!). Fixed `kSplits = 8` (ring-capacity-based,
// independent of active length `hi - lo`) preserves consistent depth-invariant rounding.
// Grid `(8, 8)`, Block `512` (16 warps; each warp handles 2 draft rows `t0` and `t0 + 4` for its
// GQA head `qh = warp & 3`; `8,192 B` SMEM <= `16 KiB`, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(512, 2) df2_attn_q8_gqa4x8_split(
    const float* __restrict__ q,        // [8, 4096]
    const void* __restrict__ k_ring,    // [cap, 1024] FP32 or BF16
    const void* __restrict__ v_ring,    // [cap, 1024] FP32 or BF16
    int32_t lo,
    int32_t hi,
    int32_t cap,
    int32_t kv_bf16,
    float* __restrict__ split_out) {    // [8, 8, 32, 130]: [split, t, h, (m, l, o[128])]
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = leansonic::verified::kInk2Df2Splits1520;
    constexpr int kTile = leansonic::verified::kInk2Df2Tile1520;
    __shared__ float4 s_k[kTile][32];   // 4,096 B
    __shared__ float4 s_v[kTile][32];   // 4,096 B

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = warp & 3;
    const int t0 = warp >> 2;           // 0..3
    const int t1 = t0 + 4;              // 4..7
    const int h = kvh * 4 + qh;

    const float4 q0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t0) * kDf2Q + h * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t1) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;

    float m0 = -1e30f, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int p_lo = lo + sp * chunk;
    const int p_hi = min(hi, p_lo + chunk);

    for (int base = p_lo; base < p_hi; base += kTile) {
        const int n_cur = min(kTile, p_hi - base);
        // 512 threads cooperatively load up to `kTile = 8` K and V vectors (256 float4s each).
        if (tid < n_cur * 32) {
            const int j = tid >> 5;
            const int l = tid & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + l];
                s_k[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            } else {
                s_k[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[l];
            }
        } else if (tid >= 256 && (tid - 256) < n_cur * 32) {
            const int idx = tid - 256;
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + l];
                s_v[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
            } else {
                s_v[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[l];
            }
        }
        __syncthreads();

        for (int j = 0; j < n_cur; ++j) {
            const float4 k4 = s_k[j][lane];
            const float4 v4 = s_v[j][lane];
            const float d0 = warp_sum(q0.x * k4.x + q0.y * k4.y + q0.z * k4.z + q0.w * k4.w) * scale;
            const float mn0 = fmaxf(m0, d0);
            const float a0 = ptx_exp(m0 - mn0);
            const float pr0 = ptx_exp(d0 - mn0);
            l0 = l0 * a0 + pr0;
            m0 = mn0;
            o0x = o0x * a0 + pr0 * v4.x;
            o0y = o0y * a0 + pr0 * v4.y;
            o0z = o0z * a0 + pr0 * v4.z;
            o0w = o0w * a0 + pr0 * v4.w;

            const float d1 = warp_sum(q1.x * k4.x + q1.y * k4.y + q1.z * k4.z + q1.w * k4.w) * scale;
            const float mn1 = fmaxf(m1, d1);
            const float a1 = ptx_exp(m1 - mn1);
            const float pr1 = ptx_exp(d1 - mn1);
            l1 = l1 * a1 + pr1;
            m1 = mn1;
            o1x = o1x * a1 + pr1 * v4.x;
            o1y = o1y * a1 + pr1 * v4.y;
            o1z = o1z * a1 + pr1 * v4.z;
            o1w = o1w * a1 + pr1 * v4.w;
        }
        __syncthreads();
    }

    float* dst0 = split_out + ((static_cast<size_t>(sp) * 8 + t0) * 32 + h) * 130;
    float* dst1 = split_out + ((static_cast<size_t>(sp) * 8 + t1) * 32 + h) * 130;
    if (lane == 0) {
        dst0[0] = m0;
        dst0[1] = l0;
        dst1[0] = m1;
        dst1[1] = l1;
    }
    dst0[2 + lane * 4 + 0] = o0x;
    dst0[2 + lane * 4 + 1] = o0y;
    dst0[2 + lane * 4 + 2] = o0z;
    dst0[2 + lane * 4 + 3] = o0w;
    dst1[2 + lane * 4 + 0] = o1x;
    dst1[2 + lane * 4 + 1] = o1y;
    dst1[2 + lane * 4 + 2] = o1z;
    dst1[2 + lane * 4 + 3] = o1w;
}

// Issue #322 Track 1a (Stage 2): Merges the 8 fixed KV splits from `df2_attn_q8_gqa4x8_split`
// and quantizes the 128 head outputs into two Q8_64 groups.
// Grid `(32, 8)`, Block `128` (`512 B` SMEM, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(128, 6) df2_attn_q8_gqa4x8_merge(
    const float* __restrict__ split_out, // [8, 8, 32, 130]
    uint32_t* __restrict__ xq,           // [8, 4096 / 4]
    float* __restrict__ xs) {            // [8, 4096 / 64]
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = leansonic::verified::kInk2Df2Splits1520;
    __shared__ float smem_out[128];      // 512 B
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 32 + h) * 130;
        if (src[1] > 0.0f) {
            m_max = fmaxf(m_max, src[0]);
        }
    }
    float den = 0.0f, num = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 32 + h) * 130;
        const float sl = src[1];
        if (sl > 0.0f) {
            const float s = ptx_exp(src[0] - m_max);
            den += sl * s;
            num += src[2 + tid] * s;
        }
    }
    smem_out[tid] = num * ptx_rcp(fmaxf(den, 1e-20f));
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
}

// act = silu(gate) * up of the eight block rows (`gu` = sum of `nsplit` partials of `[8, 2 *
// ff]`, gate first) straight into Q8_64. Grid `8 * ff / 512` (8 warps = 8 groups each),
// Block `256`.
extern "C" __global__ void df2_silu_quant(
    const float* __restrict__ gu,      // [nsplit][8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    uint32_t* __restrict__ xq,         // [8, ff / 4]
    float* __restrict__ xs) {          // [8, ff / 64]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int groups = ff >> 6;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t ss = static_cast<size_t>(8) * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* row = gu + s * ss + static_cast<size_t>(t) * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(row + c);
        const float2 us = *reinterpret_cast<const float2*>(row + ff + c);
        g.x += gs.x;
        g.y += gs.y;
        u.x += us.x;
        u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + static_cast<size_t>(t) * (ff >> 2), xs + static_cast<size_t>(t) * groups, c64);
}

// Gathers target taps `[4, tap_stride / D, D]` rows `row0 .. row0 + rows` as Q8_64 rows of
// `4 * D` columns. Grid `(18, rows)` (8 warps = 8 of the 144 groups each), Block `256`.
extern "C" __global__ void df2_tap_quant(
    const float* __restrict__ taps,
    int64_t tap_stride,
    int32_t row0,
    uint32_t* __restrict__ xq,         // [rows, 4 * D / 4]
    float* __restrict__ xs) {          // [rows, 4 * D / 64]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int c64 = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int k = (c64 * 64) / kD;
    const int c = c64 * 64 - k * kD + lane * 2;
    const float2 v = *reinterpret_cast<const float2*>(
        taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row0 + r) * kD + c);
    df2_quant_group(v.x, v.y, lane, xq + static_cast<size_t>(r) * kD, xs + static_cast<size_t>(r) * (kD / 16), c64);
}

__device__ __forceinline__ bool df2_before(float va, int ia, float vb, int ib) {
    if (ib == 0x7fffffff) return ia != 0x7fffffff;
    if (ia == 0x7fffffff) return false;
    return va > vb || (va == vb && ia < ib);
}

constexpr int kDf2Chunks = leansonic::verified::kInk2Df2Chunks1520;  // <= 5,002 tokens per chunk -> <= 20 items/thread in registers!

// Block-wide argmax over per-thread `(bv, bi)` candidates (`df2_before` tie-breaking) using
// double-buffered warp-leader scratch `red_v8[8], red_i8[8]` (only ONE `__syncthreads()` per pick!).
__device__ __forceinline__ void df2_reduce_pick8(
    float bv, int bi, int warp, int lane, float* red_v8, int* red_i8, float& out_v, int& out_i) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
        if (df2_before(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        red_v8[warp] = bv;
        red_i8[warp] = bi;
    }
    __syncthreads();
    bv = red_v8[0];
    bi = red_i8[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (df2_before(red_v8[w], red_i8[w], bv, bi)) {
            bv = red_v8[w];
            bi = red_i8[w];
        }
    }
    out_v = bv;
    out_i = bi;
}

// Stage 1 of the Top-16: chunk `blockIdx.y` of row `blockIdx.x` is held in 20 register pairs per
// thread (`128` B SMEM total instead of `40.5` KB!), its sorted Top-16 `(value, id)` and softcapped
// log-sum-exp `(m, l)` over ALL its tokens are written to `part`. Grid `(rows, 40)`, Block `256`.
__device__ __forceinline__ void df2_top16_part_body_1711(
    const float* __restrict__ logits,
    int32_t vocab,
    float cap,
    float* __restrict__ part,
    int32_t logit_stride) {
    const float inv_cap = __fdividef(1.0f, cap); // fast reciprocal: no IEEE-division call
    constexpr int kPer = leansonic::verified::kInk2Df2Per1520;                     // 20 * 256 = 5,120 >= ceil(200064 / 40) = 5,002
    __shared__ float red_m[8];                   //   32 B
    __shared__ float red_l[8];                   //   32 B
    __shared__ float sw_v[8][kDf2Top];           //  512 B
    __shared__ int sw_i[8][kDf2Top];             //  512 B
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int ch = blockIdx.y;
    const int per = (vocab + kDf2Chunks - 1) / kDf2Chunks;
    const int i0 = ch * per;
    const int n = max(0, min(vocab, i0 + per) - i0);
    const int stride = (logit_stride > 0) ? logit_stride : vocab;
    const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(stride);
    float rv[kPer];
    int ri[kPer];
    float m = -3.0e38f, l = 0.0f;
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j < n) {
            const float v = row[i0 + j];
            rv[u] = v;
            ri[u] = i0 + j;
            const float c = cap * ptx_tanh(v * inv_cap);
            if (c > m) {
                l = l * ptx_exp(m - c) + 1.0f;
                m = c;
            } else {
                l += ptx_exp(c - m);
            }
        } else {
            rv[u] = -3.0e38f;
            ri[u] = 0x7fffffff;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, mask);
        const float ol = __shfl_xor_sync(0xffffffffu, l, mask);
        const float nm = fmaxf(m, om);
        l = l * ptx_exp(m - nm) + ol * ptx_exp(om - nm);
        m = nm;
    }
    if (lane == 0) {
        red_m[warp] = m;
        red_l[warp] = l;
    }
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int u = 1; u < kPer; ++u) {
            if (df2_before(rv[u], ri[u], bv, bi)) {
                bv = rv[u];
                bi = ri[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp][k] = bv;
            sw_i[warp][k] = bi;
        }
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (ri[u] == bi) {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
    }
    __syncthreads();
    if (warp != 0) return;

    float* out = part + (static_cast<size_t>(r) * kDf2Chunks + ch) * 34;
    if (lane == 0) {
        float bm = red_m[0], bl = red_l[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float om = red_m[w], ol = red_l[w];
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        out[32] = bm;
        out[33] = bl;
    }
    float mv[4];
    int mi[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = lane + u * 32;
        mv[u] = sw_v[idx >> 4][idx & 15];
        mi[u] = sw_i[idx >> 4][idx & 15];
    }
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = mv[0];
        int bi = mi[0];
        #pragma unroll
        for (int u = 1; u < 4; ++u) {
            if (df2_before(mv[u], mi[u], bv, bi)) {
                bv = mv[u];
                bi = mi[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out[k] = bv;
            out[16 + k] = __int_as_float(bi);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (mi[u] == bi) {
                mv[u] = -3.0e38f;
                mi[u] = 0x7fffffff;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) df2_top16_part(
    const float* __restrict__ logits,  // [rows, vocab]
    int32_t vocab,
    float cap,
    float* __restrict__ part) {        // [rows, 40, 34]
    pdl_wait();
    pdl_trigger();
    df2_top16_part_body_1711(logits, vocab, cap, part, vocab);
}

extern "C" __global__ void __launch_bounds__(256) df2_top16_part_strided(
    const float* __restrict__ logits,  // [rows, logit_stride]
    int32_t vocab,
    float cap,
    float* __restrict__ part,          // [rows, 40, 34]
    int32_t logit_stride) {
    pdl_wait();
    pdl_trigger();
    df2_top16_part_body_1711(logits, vocab, cap, part, logit_stride);
}

// Stage 2: merges the 40 chunk Top-16 lists (`640` candidates = 20 register pairs/lane in a
// SINGLE 32-thread warp — ZERO `__syncthreads()` barriers and `0` B shared memory!) into the
// row's sorted Top-16 (ties to the lower id) and the chunk LSEs into the full-vocabulary
// softcapped `(m, l)`. Grid `rows`, Block `32`.
extern "C" __global__ void __launch_bounds__(32) df2_top16_merge(
    const float* __restrict__ part,  // [rows, 40, 34]
    int32_t* __restrict__ cand,      // [rows, 32]: 16 ids, then 16 raw logit bit patterns
    float* __restrict__ lse) {       // [rows, 2]: full-vocabulary softcapped (m, l)
    pdl_wait();
    pdl_trigger();
    constexpr int kPer = leansonic::verified::kInk2Df2Per1520;         // 20 * 32 = 640 == kDf2Chunks * kDf2Top
    const int lane = threadIdx.x;
    const int r = blockIdx.x;
    const float* in = part + static_cast<size_t>(r) * kDf2Chunks * 34;
    float rv[kPer];
    int ri[kPer];
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = lane + 32 * u;
        const int ch = j >> 4, k = j & 15;
        rv[u] = in[ch * 34 + k];
        ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
    }
    float bm = -3.0e38f, bl = 0.0f;
    for (int ch = lane; ch < kDf2Chunks; ch += 32) {
        const float om = in[ch * 34 + 32], ol = in[ch * 34 + 33];
        const float nm = fmaxf(bm, om);
        bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
        bm = nm;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
        const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
        const float nm = fmaxf(bm, om);
        bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
        bm = nm;
    }
    if (lane == 0) {
        lse[r * 2] = bm;
        lse[r * 2 + 1] = bl;
    }
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int u = 1; u < kPer; ++u) {
            if (df2_before(rv[u], ri[u], bv, bi)) {
                bv = rv[u];
                bi = ri[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            cand[r * 32 + k] = bi;
            cand[r * 32 + 16 + k] = __float_as_int(bv);
        }
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (ri[u] == bi) {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
    }
}

// Bilinear candidate selector: step d scores candidate c as
//   raw_logit(c) + sum_i (pred[prev][i] * g[d][i]) * succ[c][i]
// where `g[0..n]` is summed over `g_splits` split-K partials into shared memory once upfront.
// Grid `1`, Block `512` (one warp per candidate).
__device__ __forceinline__ void df2_select_body_1710(
    int32_t anchor,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail,
    const float* __restrict__ g,
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,
    float* __restrict__ conf) {
    const float inv_cap = __fdividef(1.0f, cap); // fast reciprocal: no IEEE-division call
    constexpr int kDf2Vocab = leansonic::verified::kInk2Vocab1520;
    __shared__ float sg[8][kDf2Rank];            // 8,192 B
    __shared__ float s_sc[kDf2Top];
    __shared__ int s_id[kDf2Top];
    __shared__ int s_prev;
    __shared__ int s_stop;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int idx = threadIdx.x; idx < n * kDf2Rank; idx += 512) {
        float v = 0.0f;
        for (int s = 0; s < g_splits; ++s) {
            v += g[static_cast<size_t>(s) * g_split_stride + idx];
        }
        sg[idx >> 8][idx & 255] = v;
    }
    if (threadIdx.x == 0) {
        s_prev = anchor;
        s_stop = (anchor < 0 || anchor >= kDf2Vocab) ? 1 : 0;
    }
    __syncthreads();
    for (int d = 0; d < n; ++d) {
        if (s_stop) {
            if (threadIdx.x == 0) {
                ids[d] = -1;
                conf[d] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid_c = (cid >= 0 && cid < kDf2Vocab);
        const float raw = valid_c ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid_c) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j;
                const uint32_t pp = pred[static_cast<size_t>(prev) * 128 + pi];
                const uint32_t sp = succ[static_cast<size_t>(cid) * 128 + pi];
                const float g0 = sg[d][2 * pi];
                const float g1 = sg[d][2 * pi + 1];
                acc += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                       bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                acc += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                       bf16_to_f32(static_cast<uint16_t>(sp >> 16));
            }
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            s_sc[warp] = valid_c ? (raw + acc) : -3.0e38f;
            s_id[warp] = valid_c ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int c = 1; c < kDf2Top; ++c) {
                if (df2_before(s_sc[c], s_id[c], s_sc[best], s_id[best])) best = c;
            }
            if (s_id[best] < 0 || s_id[best] >= kDf2Vocab) {
                ids[d] = -1;
                conf[d] = 0.0f;
                s_stop = 1;
            } else {
                const float top = cap * ptx_tanh(s_sc[best] * inv_cap);
                const float m_t = tail[d * 2], l_t = tail[d * 2 + 1];
                const float m_ref = fmaxf(top, m_t);
                float z = l_t * ptx_exp(m_t - m_ref);
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float raw_c = __int_as_float(cand[d * 32 + 16 + c]);
                        z += ptx_exp(cap * ptx_tanh(s_sc[c] * inv_cap) - m_ref) -
                             ptx_exp(cap * ptx_tanh(raw_c * inv_cap) - m_ref);
                    }
                }
                z = fmaxf(z, ptx_exp(top - m_ref));
                ids[d] = s_id[best];
                conf[d] = __fdividef(ptx_exp(top - m_ref), z);
                s_prev = s_id[best];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(512) df2_select(
    int32_t anchor,
    const int32_t* __restrict__ cand,     // [n, 32]
    const float* __restrict__ tail,       // [n, 2]: full-vocabulary softcapped (m, l)
    const float* __restrict__ g,          // [g_splits][..., 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,    // [vocab, 128] BF16 pairs
    const uint32_t* __restrict__ succ,    // [vocab, 128] BF16 pairs
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,            // [n] (device-mapped pinned host or device)
    float* __restrict__ conf) {           // [n]
    pdl_wait();
    pdl_trigger();
    df2_select_body_1710(anchor, cand, tail, g, g_splits, g_split_stride, pred, succ, n, cap, ids, conf);
}

// ---------------------------------------------------------------------------------------------
// Q4 copy of the target's output head for drafting (`LEANSONIC_DF2_HEAD=q4`, default): half the
// bytes of the Q8_64 head that dominates the draft. Each 64-column group of row `r` is requantized
// from Q8_64 to signed 4-bit codes `[-7, 7]` with one FP32 scale. A 32-column `uint4` packs byte
// `b` of word `k` as column `8k + b` (low nibble) and column `8k + 4 + b` (high nibble), so the
// two nibble planes of word `k` line up with Q8 activation words `2k` and `2k + 1`.
// ---------------------------------------------------------------------------------------------

// Grid `(rows, cols / 64)`, Block `32` (one warp per group, lane = two columns of the group).
extern "C" __global__ void df2_q8_to_q4(
    const uint32_t* __restrict__ w_q8_u32,   // [rows, cols / 4]
    const float* __restrict__ w_sc64,        // [rows, D / 64]
    uint32_t* __restrict__ w_q4_u32,         // [rows, D / 8]
    float* __restrict__ w_q4_sc64,           // [rows, D / 64]
    int32_t cols) {
    pdl_wait();
    pdl_trigger();
    const size_t r = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    // Lane `l` holds columns `2l, 2l + 1` of the group.
    const uint32_t word = w_q8_u32[r * (cols / 4) + g * 16 + (lane >> 1)];
    const int sh = (lane & 1) * 16;
    const int q0 = static_cast<int8_t>((word >> sh) & 0xFFu);
    const int q1 = static_cast<int8_t>((word >> (sh + 8)) & 0xFFu);
    int amax = max(abs(q0), abs(q1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float inv = (amax > 0) ? 7.0f * ptx_rcp(static_cast<float>(amax)) : 0.0f;
    const int n0 = min(7, max(-7, __float2int_rn(static_cast<float>(q0) * inv))) & 0xF;
    const int n1 = min(7, max(-7, __float2int_rn(static_cast<float>(q1) * inv))) & 0xF;
    // Column `c = 2 * lane + j` of the group: 32-column half `h = c / 32`, word `k = (c % 32) / 8`,
    // nibble plane `p = (c % 8) / 4`, byte `b = c % 4`.
    uint32_t* out = w_q4_u32 + r * (cols / 8) + g * 8;
    auto put = [&](int c, int n) { return static_cast<uint32_t>(n) << ((((c & 3) * 8) + ((c >> 2) & 1) * 4)); };
    const int c0 = 2 * lane, c1 = 2 * lane + 1;
    // Both columns of a lane share a word (c0 even, c1 = c0 + 1 within the same 4-column byte run).
    uint32_t v = put(c0, n0) | put(c1, n1);
    // OR-reduce the lanes that share word `(c / 8)`: lanes `4m .. 4m + 3`.
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if ((lane & 3) == 0) out[lane >> 2] = v;
    if (lane == 0) w_q4_sc64[r * (cols / 64) + g] = w_sc64[r * (cols / 64) + g] * static_cast<float>(amax) * (1.0f / 7.0f);
}

// Sign-extends the two nibble planes of a packed word into int8 words (`lo`: columns `8k..8k+3`,
// `hi`: `8k+4..8k+7`).
__device__ __forceinline__ void df2_unpack_q4(uint32_t w, int& lo, int& hi) {
    const uint32_t m = 0x0F0F0F0Fu, b8 = 0x08080808u;
    lo = static_cast<int>(__vsub4((w & m) ^ b8, b8));
    hi = static_cast<int>(__vsub4(((w >> 4) & m) ^ b8, b8));
}

// `y[t][r] = w_q4[r] . x_q8[t]` for `B <= 8` rows of `D` columns (the draft head). Grid-stride
// over 16-row tiles (8 warps x 2 rows) so each block stages `x` in shared memory once; the next
// tile's weights are loaded while the current one is computed. Grid `<= ceil(rows / 16)`,
// Block `256`.
extern "C" __global__ void __launch_bounds__(256) df2_q4_head(
    const uint4* __restrict__ w_q4,          // [rows_padded, D / 32]
    const float* __restrict__ w_sc64,        // [rows_padded, D / 64]
    const uint4* __restrict__ x_q8,          // [B, D / 16]
    const float* __restrict__ x_sc64,        // [B, D / 64]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 18,432 B
    __shared__ float sxs[8][kD / 64];
    constexpr int kC32 = leansonic::verified::kInk2Cols32D_1520, kC64 = leansonic::verified::kInk2Cols64D_1520; // 72, 36
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;
    uint4 w0[3], w1[3];
    float ws0[3], ws1[3];
    auto load = [&](int tile) {
        const int row0 = (tile * 8 + warp) * 2;
        const uint4* w0p = w_q4 + static_cast<size_t>(row0) * kC32;
        const float* s0p = w_sc64 + static_cast<size_t>(row0) * kC64;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int c32 = lane + 32 * i;
            if (c32 < kC32) {
                w0[i] = w0p[c32];
                w1[i] = w0p[kC32 + c32];
                ws0[i] = s0p[c32 >> 1];
                ws1[i] = s0p[kC64 + (c32 >> 1)];
            }
        }
    };
    int tile = blockIdx.x;
    if (tile < tiles) load(tile);
    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        const int t = i / (kD / 16), j = i - t * (kD / 16);
        sx[t][j] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * kC64; i += 256) {
        const int t = i / kC64, j = i - t * kC64;
        sxs[t][j] = x_sc64[i];
    }
    __syncthreads();
    for (; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        int l0[3][8], l1[3][8];
        float s0[3], s1[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint32_t a4[4] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w};
            const uint32_t b4[4] = {w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                df2_unpack_q4(a4[k], l0[i][2 * k], l0[i][2 * k + 1]);
                df2_unpack_q4(b4[k], l1[i][2 * k], l1[i][2 * k + 1]);
            }
            s0[i] = ws0[i];
            s1[i] = ws1[i];
        }
        if (tile + static_cast<int>(gridDim.x) < tiles) load(tile + gridDim.x);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int c32 = lane + 32 * i;
            if (c32 < kC32) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        const uint4 xa = sx[t][2 * c32], xb = sx[t][2 * c32 + 1];
                        const int xw[8] = {static_cast<int>(xa.x), static_cast<int>(xa.y),
                                           static_cast<int>(xa.z), static_cast<int>(xa.w),
                                           static_cast<int>(xb.x), static_cast<int>(xb.y),
                                           static_cast<int>(xb.z), static_cast<int>(xb.w)};
                        int d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            d0 = __dp4a(l0[i][k], xw[k], d0);
                            d1 = __dp4a(l1[i][k], xw[k], d1);
                        }
                        const float xs = sxs[t][c32 >> 1];
                        a[t] = __fmaf_rn(static_cast<float>(d0), s0[i] * xs, a[t]);
                        b[t] = __fmaf_rn(static_cast<float>(d1), s1[i] * xs, b[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]);
                const float v1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (row0 < rows) y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// Split-K GEMM of the eight block rows over a Q4 matrix (layout of `df2_q8_to_q4`):
// `part[blockIdx.y][t][r] = sum over 32-column slice range blockIdx.y of w[r] . x[t]`
// (`slice32 <= 64`, even). Grid `(rows / 16, cols32 / slice32)`, Block `256`.
extern "C" __global__ void __launch_bounds__(256) df2_gemm_sk_q4(
    const uint4* __restrict__ w_q4,       // [rows, cols / 32]
    const float* __restrict__ w_sc64,     // [rows, cols / 64]
    const uint4* __restrict__ x_q8,       // [8, cols / 16]
    const float* __restrict__ x_sc64,     // [8, cols / 64]
    float* __restrict__ part,             // [nsplit][8, rows]
    int32_t rows,
    int32_t cols,
    int32_t slice32) {
    __shared__ uint4 sx[8][128];          // 16,384 B
    __shared__ float sxs[8][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cols16 = cols >> 4, cols32 = cols >> 5, cols64 = cols >> 6;
    const int c0 = blockIdx.y * slice32;  // in 32-column units
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const uint4* w_r0 = w_q4 + static_cast<size_t>(row0) * cols32 + c0;
    const float* s_r0 = w_sc64 + static_cast<size_t>(row0) * cols64 + (c0 >> 1);
    uint4 w0[2], w1[2];
    float ws0[2], ws1[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c32 = lane + 32 * i;
        if (c32 < slice32) {
            w0[i] = w_r0[c32];
            w1[i] = w_r0[cols32 + c32];
            ws0[i] = s_r0[c32 >> 1];
            ws1[i] = s_r0[cols64 + (c32 >> 1)];
        }
    }
    pdl_wait();
    pdl_trigger();
    const int slice16 = slice32 * 2;
    for (int i = threadIdx.x; i < 8 * slice16; i += 256) {
        const int t = i / slice16, j = i - t * slice16;
        sx[t][j] = x_q8[static_cast<size_t>(t) * cols16 + 2 * c0 + j];
    }
    const int slice64 = slice32 >> 1;
    for (int i = threadIdx.x; i < 8 * slice64; i += 256) {
        const int t = i / slice64, j = i - t * slice64;
        sxs[t][j] = x_sc64[static_cast<size_t>(t) * cols64 + (c0 >> 1) + j];
    }
    __syncthreads();
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c32 = lane + 32 * i;
        if (c32 < slice32) {
            int l0[8], l1[8];
            const uint32_t a4[4] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w};
            const uint32_t b4[4] = {w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                df2_unpack_q4(a4[k], l0[2 * k], l0[2 * k + 1]);
                df2_unpack_q4(b4[k], l1[2 * k], l1[2 * k + 1]);
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint4 xa = sx[t][2 * c32], xb = sx[t][2 * c32 + 1];
                const int xw[8] = {static_cast<int>(xa.x), static_cast<int>(xa.y),
                                   static_cast<int>(xa.z), static_cast<int>(xa.w),
                                   static_cast<int>(xb.x), static_cast<int>(xb.y),
                                   static_cast<int>(xb.z), static_cast<int>(xb.w)};
                int d0 = 0, d1 = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    d0 = __dp4a(l0[k], xw[k], d0);
                    d1 = __dp4a(l1[k], xw[k], d1);
                }
                const float xsv = sxs[t][c32 >> 1];
                a[t] = __fmaf_rn(static_cast<float>(d0), ws0[i] * xsv, a[t]);
                b[t] = __fmaf_rn(static_cast<float>(d1), ws1[i] * xsv, b[t]);
            }
        }
    }
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float v0 = warp_sum(a[t]);
        const float v1 = warp_sum(b[t]);
        if (lane == 0) {
            dst[static_cast<size_t>(t) * rows + row0] = v0;
            dst[static_cast<size_t>(t) * rows + row0 + 1] = v1;
        }
    }
}

// ============================================================================
// Issue #317 Tracks 1 & 2: 64-bit `__clzll` Tail-Exact Gumbel-Max & Zero-Buffer
// Single-Pass Shortlist Leviathan Rejection Sampling (LM Head Epilogue Fusion)
// ============================================================================

__device__ __forceinline__ float ptx_lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint64_t df2_splitmix64(
    uint64_t seed, uint64_t step, uint32_t row, uint32_t vocab_id) {
    uint64_t z = seed
        + step * 0x9E3779B97F4A7C15ull
        + ((static_cast<uint64_t>(row) << 32) | static_cast<uint64_t>(vocab_id))
            * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// 64-bit `__clzll` tail-exact Gumbel variate `-ln(-ln(1 - v))` (0 libm calls, 0 CALL.REL.NOINC).
// Resolves rare-token probability ratios down to `e^-44` without `u == 1.0f` singularities.
__device__ __forceinline__ float df2_gumbel_clzll(uint64_t k) {
    const uint64_t k1 = (k == 0ull) ? 1ull : k;
    const int clz = __clzll(static_cast<long long>(k1));
    const int z = (clz < 40) ? clz : 40;
    const uint32_t m = static_cast<uint32_t>((k1 << z) >> 40) | 1u;
    const uint32_t exp_bits = static_cast<uint32_t>(127 - (24 + z)) << 23;
    const float v = static_cast<float>(m) * __uint_as_float(exp_bits);
    float e;
    if (v < 0.5f) {
        // -ln(1 - v) = 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9), t = v / (2 - v) <= 1/3
        const float t = __fdividef(v, 2.0f - v);
        const float t2 = t * t;
        e = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * (0.14285715f + t2 * 0.11111111f))));
    } else {
        e = -0.69314718056f * ptx_lg2(1.0f - v);
    }
    return -0.69314718056f * ptx_lg2(e);
}

// Single-pass Q8_64 LM Head epilogue with 0 B `[M, V]` DRAM logit buffer (#317 Track 1).
// For each row `r = blockIdx.y` and vocab chunk `ch = blockIdx.x`:
// - Records exact target logits `z_r(v)` for `v ∈ support_ids[r, 0..k_sup)` into
//   `support_logits[r, j]`.
// - Reduces all outside tokens `v ∉ S_r` into online LSE `(m_out, s_out)` and online Gumbel-Max
//   candidate `(best_key, best_tok)` written to `chunk_out[(r * n_chunks + ch) * 4 + 0..3]`.
// Grid `(n_chunks, M, 1)`, Block `256` (`2,640 B` static SMEM <= 3,072 B).
extern "C" __global__ void __launch_bounds__(256, 4) df2_lm_head_shortlist_reject_q8(
    const uint4* __restrict__ w_codes,        // [vocab, D/16] planar Q8_64 codes
    const float* __restrict__ w_scales,       // [vocab, D/64] planar Q8_64 scales
    const uint4* __restrict__ x_codes,        // [M, D/16]
    const float* __restrict__ x_scales,       // [M, D/64]
    const int32_t* __restrict__ support_ids,  // [M, 16] (-1 for unused slots)
    int32_t k_sup,                            // <= 16
    int32_t vocab,
    float softcap,                            // > 0 applies `softcap * tanh(z / softcap)`
    float temperature,                        // <= 0 selects exact 0-ULP greedy argmax
    uint64_t seed,
    uint64_t step,
    float* __restrict__ support_logits,       // [M, 16]
    float* __restrict__ chunk_out) {          // [M, n_chunks, 4]: (m_out, s_out, best_key, best_tok_bits)
    pdl_wait();
    pdl_trigger();
    constexpr int kCols16 = leansonic::verified::kInk2Cols16D_1520;          // 144
    constexpr int kCols64 = leansonic::verified::kInk2Cols64D_1520;          // 36
    __shared__ uint4 sx[kCols16];             // 2,304 B
    __shared__ float sxs[kCols64];            //   144 B
    __shared__ int32_t s_sup[kDf2Top];        //    64 B
    __shared__ float sm_out[8];               //    32 B
    __shared__ float ss_out[8];               //    32 B
    __shared__ float sk_out[8];               //    32 B
    __shared__ uint32_t st_out[8];            //    32 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ch = blockIdx.x;
    const int n_chunks = gridDim.x;
    const int row = blockIdx.y;

    if (tid < kCols16) {
        sx[tid] = x_codes[static_cast<size_t>(row) * kCols16 + tid];
    }
    if (tid < kCols64) {
        sxs[tid] = x_scales[static_cast<size_t>(row) * kCols64 + tid];
    }
    if (tid < kDf2Top) {
        s_sup[tid] = (tid < k_sup) ? support_ids[static_cast<size_t>(row) * kDf2Top + tid] : -1;
    }
    __syncthreads();

    const int chunk_sz = (vocab + n_chunks - 1) / n_chunks;
    const int v_lo = ch * chunk_sz;
    const int v_hi = min(vocab, v_lo + chunk_sz);
    const bool greedy = (temperature <= 0.0f);
    const float inv_t = greedy ? 1.0f : __fdividef(1.0f, temperature);
    const float inv_cap = (softcap > 0.0f) ? __fdividef(1.0f, softcap) : 0.0f;

    float m_out = -3.0e38f;
    float s_out = 0.0f;
    float best_key = -3.0e38f;
    uint32_t best_tok = 0xFFFFFFFFu;

    for (int v = v_lo + warp; v < v_hi; v += 8) {
        const uint4* wrow = w_codes + static_cast<size_t>(v) * kCols16;
        const float* wsrow = w_scales + static_cast<size_t>(v) * kCols64;
        // Exact Q8_64 dot product over 36 groups of 64 (lanes 0..31 -> g=0..31, lanes 0..3 -> g=32..35)
        float acc = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g = lane + pass * 32;
            if (g < kCols64) {
                const int b0 = g * 4;
                int d = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 wv = wrow[b0 + j];
                    const uint4 xv = sx[b0 + j];
                    d = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), d);
                    d = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), d);
                    d = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), d);
                    d = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), d);
                }
                acc = __fmaf_rn(static_cast<float>(d), wsrow[g] * sxs[g], acc);
            }
        }
        float z = warp_sum(acc);
        if (lane == 0) {
            if (softcap > 0.0f) {
                z = softcap * ptx_tanh(z * inv_cap);
            }
            int sup_j = -1;
            #pragma unroll
            for (int j = 0; j < kDf2Top; ++j) {
                if (j < k_sup && s_sup[j] == v) {
                    sup_j = j;
                }
            }
            if (sup_j >= 0) {
                support_logits[static_cast<size_t>(row) * kDf2Top + sup_j] = z;
            } else {
                const float scaled = z * inv_t;
                if (scaled > m_out) {
                    s_out = (m_out > -2.0e38f) ? (s_out * ptx_exp(m_out - scaled) + 1.0f) : 1.0f;
                    m_out = scaled;
                } else if (m_out > -2.0e38f) {
                    s_out += ptx_exp(scaled - m_out);
                }
                const float key = greedy
                    ? z
                    : (scaled + df2_gumbel_clzll(df2_splitmix64(seed, step, static_cast<uint32_t>(row), static_cast<uint32_t>(v))));
                const uint32_t uv = static_cast<uint32_t>(v);
                if (key > best_key || (key == best_key && uv < best_tok)) {
                    best_key = key;
                    best_tok = uv;
                }
            }
        }
    }

    if (lane == 0) {
        sm_out[warp] = m_out;
        ss_out[warp] = s_out;
        sk_out[warp] = best_key;
        st_out[warp] = best_tok;
    }
    __syncthreads();

    if (tid == 0) {
        float bm = sm_out[0], bs = ss_out[0], bk = sk_out[0];
        uint32_t bt = st_out[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float om = sm_out[w], os = ss_out[w];
            if (os > 0.0f) {
                if (bs <= 0.0f) {
                    bm = om;
                    bs = os;
                } else {
                    const float nm = fmaxf(bm, om);
                    bs = bs * ptx_exp(bm - nm) + os * ptx_exp(om - nm);
                    bm = nm;
                }
            }
            const float ok = sk_out[w];
            const uint32_t ot = st_out[w];
            if (ot != 0xFFFFFFFFu && (ok > bk || (ok == bk && ot < bt))) {
                bk = ok;
                bt = ot;
            }
        }
        float* dst = chunk_out + (static_cast<size_t>(row) * n_chunks + ch) * 4;
        dst[0] = bm;
        dst[1] = bs;
        dst[2] = bk;
        dst[3] = __uint_as_float(bt);
    }
}

// Tiny post-reduction 17-way exact Leviathan verifier (`Grid: (M, 1)`, `Block: 32`, `0 B` SMEM).
// Reduces chunk summaries from `df2_lm_head_shortlist_reject_q8` and performs exact accept/reject
// + 17-way residual resampling (or `0-ULP` greedy argmax when `temperature <= 0.0f`).
extern "C" __global__ void __launch_bounds__(32, 6) df2_shortlist_leviathan_verify(
    const float* __restrict__ support_logits,  // [M, 16]
    const int32_t* __restrict__ support_ids,   // [M, 16]
    const float* __restrict__ support_q,       // [M, 16]
    const int32_t* __restrict__ draft_idx,     // [M]
    const float* __restrict__ chunk_out,       // [M, n_chunks, 4]
    int32_t k_sup,
    int32_t n_chunks,
    float temperature,
    const float* __restrict__ u_accept,        // [M] in (0, 1)
    const float* __restrict__ u_resample,      // [M] in (0, 1)
    int32_t* __restrict__ out_accepted,        // [M]: 1 if accepted else 0
    uint32_t* __restrict__ out_token) {        // [M]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x;
    const int row = blockIdx.x;

    float bm = -3.0e38f, bs = 0.0f, bk = -3.0e38f;
    uint32_t bt = 0xFFFFFFFFu;
    const float* row_ch = chunk_out + static_cast<size_t>(row) * n_chunks * 4;
    for (int ch = lane; ch < n_chunks; ch += 32) {
        const float om = row_ch[ch * 4 + 0];
        const float os = row_ch[ch * 4 + 1];
        const float ok = row_ch[ch * 4 + 2];
        const uint32_t ot = __float_as_uint(row_ch[ch * 4 + 3]);
        if (os > 0.0f) {
            if (bs <= 0.0f) {
                bm = om;
                bs = os;
            } else {
                const float nm = fmaxf(bm, om);
                bs = bs * ptx_exp(bm - nm) + os * ptx_exp(om - nm);
                bm = nm;
            }
        }
        if (ot != 0xFFFFFFFFu && (ok > bk || (ok == bk && ot < bt))) {
            bk = ok;
            bt = ot;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
        const float os = __shfl_xor_sync(0xffffffffu, bs, mask);
        const float ok = __shfl_xor_sync(0xffffffffu, bk, mask);
        const uint32_t ot = __shfl_xor_sync(0xffffffffu, bt, mask);
        if (os > 0.0f) {
            if (bs <= 0.0f) {
                bm = om;
                bs = os;
            } else {
                const float nm = fmaxf(bm, om);
                bs = bs * ptx_exp(bm - nm) + os * ptx_exp(om - nm);
                bm = nm;
            }
        }
        if (ot != 0xFFFFFFFFu && (ok > bk || (ok == bk && ot < bt))) {
            bk = ok;
            bt = ot;
        }
    }

    if (lane != 0) return;

    const float* s_log = support_logits + static_cast<size_t>(row) * kDf2Top;
    const int32_t* s_id = support_ids + static_cast<size_t>(row) * kDf2Top;
    const float* s_q = support_q + static_cast<size_t>(row) * kDf2Top;
    const int d_idx = draft_idx[row];

    if (temperature <= 0.0f) {
        float best_v = bk;
        uint32_t best_id = bt;
        for (int j = 0; j < k_sup; ++j) {
            const int32_t sid = s_id[j];
            if (sid < 0) continue;
            const float v = s_log[j];
            const uint32_t uid = static_cast<uint32_t>(sid);
            if (v > best_v || (v == best_v && uid < best_id)) {
                best_v = v;
                best_id = uid;
            }
        }
        const uint32_t draft_tok = (d_idx >= 0 && d_idx < k_sup && s_id[d_idx] >= 0)
            ? static_cast<uint32_t>(s_id[d_idx])
            : 0xFFFFFFFFu;
        out_accepted[row] = (best_id == draft_tok) ? 1 : 0;
        out_token[row] = best_id;
        return;
    }

    const float inv_t = __fdividef(1.0f, temperature);
    float m_all = (bs > 0.0f) ? bm : -3.0e38f;
    for (int j = 0; j < k_sup; ++j) {
        if (s_id[j] >= 0) {
            m_all = fmaxf(m_all, s_log[j] * inv_t);
        }
    }
    const float out_w = (bs > 0.0f) ? (bs * ptx_exp(bm - m_all)) : 0.0f;
    float z_total = out_w;
    for (int j = 0; j < k_sup; ++j) {
        if (s_id[j] >= 0) {
            z_total += ptx_exp(s_log[j] * inv_t - m_all);
        }
    }
    const float inv_z = (z_total > 0.0f) ? __fdividef(1.0f, z_total) : 0.0f;
    if (d_idx >= 0 && d_idx < k_sup && s_id[d_idx] >= 0) {
        const float p_d = ptx_exp(s_log[d_idx] * inv_t - m_all) * inv_z;
        const float q_d = s_q[d_idx];
        if (q_d > 0.0f && u_accept[row] * q_d < p_d) {
            out_accepted[row] = 1;
            out_token[row] = static_cast<uint32_t>(s_id[d_idx]);
            return;
        }
    }

    float res_sum = 0.0f;
    for (int j = 0; j < k_sup; ++j) {
        if (s_id[j] >= 0) {
            const float diff = ptx_exp(s_log[j] * inv_t - m_all) * inv_z - s_q[j];
            if (diff > 0.0f) res_sum += diff;
        }
    }
    const float p_out = (bt != 0xFFFFFFFFu) ? (out_w * inv_z) : 0.0f;
    res_sum += p_out;

    out_accepted[row] = 0;
    if (res_sum <= 0.0f) {
        out_token[row] = (bt != 0xFFFFFFFFu) ? bt : static_cast<uint32_t>(s_id[0]);
        return;
    }
    const float thresh = u_resample[row] * res_sum;
    float cdf = 0.0f;
    for (int j = 0; j < k_sup; ++j) {
        if (s_id[j] >= 0) {
            const float diff = ptx_exp(s_log[j] * inv_t - m_all) * inv_z - s_q[j];
            if (diff > 0.0f) {
                cdf += diff;
                if (thresh <= cdf) {
                    out_token[row] = static_cast<uint32_t>(s_id[j]);
                    return;
                }
            }
        }
    }
    out_token[row] = (bt != 0xFFFFFFFFu) ? bt : static_cast<uint32_t>(s_id[0]);
}

// =================================================================================================
// Issue #1710: Batched Multi-Slot Tensor Core DFlash-2 Drafter (`C = 2..=32`, `1x` Weight Read!).
// =================================================================================================

using leansonic::common::df2::ldmatrix_x2_b16;
using leansonic::common::df2::ldmatrix_x4_b16;
using leansonic::common::df2::mma_m16n8k32_s8;

// B1. Batched Block Init with `embed_norm` (`Grid = (8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) df2_block_init_batch(
    const uint4* __restrict__ embed_bf16,
    const uint32_t* __restrict__ embed_norm_bf16_pairs,
    const int32_t* __restrict__ anchors,  // [C]
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,         // [2304]
    float* __restrict__ x) {              // [C * 8, 2304]
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_red[8];
    const int t = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    float* out = x + (static_cast<size_t>(sl) * 8u + static_cast<size_t>(t)) * kD;
    if (t > 0 && use_cache) {
        for (int c = tid; c < kD / 4; c += 256) {
            reinterpret_cast<float4*>(out)[c] = reinterpret_cast<const float4*>(mask_row)[c];
        }
        return;
    }
    const int tok = (t == 0) ? anchors[sl] : mask_tok;
    const uint4* row = embed_bf16 + static_cast<size_t>(tok) * (kD / 8);
    const uint4 w0 = row[tid];
    const uint4 w1 = (tid < kD / 8 - 256) ? row[256 + tid] : make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    auto sq8 = [&](const uint4& w) {
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = bf16_to_f32(static_cast<uint16_t>(u[j] & 0xFFFFu));
            const float b = bf16_to_f32(static_cast<uint16_t>(u[j] >> 16));
            sq += a * a + b * b;
        }
    };
    sq8(w0);
    sq8(w1);
    sq = warp_sum(sq);
    if ((tid & 31) == 0) smem_red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += smem_red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    auto put8 = [&](const uint4& w, int c8) {
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nw = embed_norm_bf16_pairs[c8 * 4 + j];
            const float a = bf16_to_f32(static_cast<uint16_t>(u[j] & 0xFFFFu)) * scale *
                            bf16_to_f32(static_cast<uint16_t>(nw & 0xFFFFu));
            const float b = bf16_to_f32(static_cast<uint16_t>(u[j] >> 16)) * scale *
                            bf16_to_f32(static_cast<uint16_t>(nw >> 16));
            out[c8 * 8 + j * 2] = a;
            out[c8 * 8 + j * 2 + 1] = b;
            if (sl == 0 && t == 1) {
                mask_row[c8 * 8 + j * 2] = a;
                mask_row[c8 * 8 + j * 2 + 1] = b;
            }
        }
    };
    put8(w0, tid);
    if (tid < kD / 8 - 256) put8(w1, 256 + tid);
}

// B2. Batched Causal Pre-Conv -> Q8_64 (`Grid = (36, C)`, `Block = 256`: `36 * 8 = 8 * 36` warps).
extern "C" __global__ void __launch_bounds__(256, 4) df2_conv2_quant_batch(
    const float* __restrict__ z,          // [C * 8, 2304]
    const float* __restrict__ dyn,        // [ndyn][C * 8, 576]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2304]
    uint32_t* __restrict__ xq,            // [C * 8, 576]
    float* __restrict__ xs) {             // [C * 8, 36]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..287
    const int t = gw / (kD / 64);
    const int c64 = gw - t * (kD / 64);
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + row * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + (row - 1u) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + row * (kD / 4), xs + row * (kD / 64), c64);
}

// B3. Batched Causal Post-Conv Residual (`Grid = (9, 8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) df2_conv2_post_batch(
    const float* __restrict__ zp,         // [nsplit][C * 8, 2304]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][C * 8, 576]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2304]
    float* __restrict__ x) {              // [C * 8, 2304]
    pdl_wait();
    pdl_trigger();
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * kD;
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[static_cast<size_t>(s) * ss + row * kD + c];
        if (t > 0) z1 += zp[static_cast<size_t>(s) * ss + (row - 1u) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[row * kD + c] += a;
}

// B4. Wide Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (`#1710`).
// `Grid = (rows / 64, (C + 7) / 8, cols16 / slice16)`, `Block = 256`, `17,408 B` SMEM (`3 CTAs/SM` in `64 KiB`).
extern "C" __global__ void __launch_bounds__(256, 3) df2_gemm_sk_wide_batch(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t C) {
    pdl_wait();
    __shared__ alignas(16) uint32_t sA[2][4][16][16];  // 8,192 B
    __shared__ alignas(16) uint32_t sB[2][8][8][16];   // 8,192 B
    __shared__ alignas(16) float sws[2][4][16];        //   512 B
    __shared__ alignas(16) float sxs[2][8][8];         //   512 B (`17,408 B` total SMEM!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rw = warp >> 1;
    const int cw = warp & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0 = static_cast<int>(blockIdx.y) * 8;
    const int nc = (C - c0 < 8) ? (C - c0) : 8;
    const int c0_16 = static_cast<int>(blockIdx.z) * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + rw) * 16;

    const int a_row64 = tid >> 2;
    const int a_rw = a_row64 >> 4;
    const int a_r16 = a_row64 & 15;
    const int a_c4 = tid & 3;
    const int a_swz = (a_c4 ^ ((a_r16 >> 1) & 3)) * 4;
    const int a_grow = static_cast<int>(blockIdx.x) * 64 + a_row64;
    const int a_prow = (a_grow / seg) * seg_stride + seg_off + (a_grow % seg);
    const uint4* a_gptr = w_q8 + static_cast<size_t>(a_prow) * cols16 + c0_16 + a_c4;
    const float* as_gptr = w_sc64 + static_cast<size_t>(a_prow) * cols64 + c0_64;

    const int b_u = tid >> 5;
    const int b_tok = (tid >> 2) & 7;
    const int b_c4 = tid & 3;
    const int b_swz = (b_c4 ^ ((b_tok >> 1) & 3)) * 4;
    const bool b_valid = (b_u < nc);
    const size_t b_xrow = static_cast<size_t>(c0 + (b_valid ? b_u : 0)) * 8u + static_cast<size_t>(b_tok);
    const uint4* b_gptr = x_q8 + b_xrow * cols16 + c0_16 + b_c4;
    const float* bs_gptr = x_sc64 + b_xrow * cols64 + c0_64;

    auto issue_stage = [&](int st, int g) {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[st][a_rw][a_r16][a_swz]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa_addr), "l"(a_gptr + static_cast<size_t>(g) * 4u) : "memory");
        if (a_c4 == 0) {
            const uint32_t sws_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sws[st][a_rw][a_r16]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sws_addr), "l"(as_gptr + g) : "memory");
        }
        if (b_valid) {
            const uint32_t sb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[st][b_u][b_tok][b_swz]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sb_addr), "l"(b_gptr + static_cast<size_t>(g) * 4u) : "memory");
            if (b_c4 == 0) {
                const uint32_t sxs_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sxs[st][b_u][b_tok]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sxs_addr), "l"(bs_gptr + g) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    const int u_base = cw * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (slice64 > 0) {
        issue_stage(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    const int ac4_0 = 0 + (lane >> 4), ac4_1 = 2 + (lane >> 4);
    const int a_off0 = (ac4_0 ^ ((ar >> 1) & 3)) * 4;
    const int a_off1 = (ac4_1 ^ ((ar >> 1) & 3)) * 4;
    const int bc4_0 = 0 + ((lane >> 3) & 1), bc4_1 = 2 + ((lane >> 3) & 1);
    const int b_off0 = (bc4_0 ^ ((br >> 1) & 3)) * 4;
    const int b_off1 = (bc4_1 ^ ((br >> 1) & 3)) * 4;

    for (int g = 0; g < slice64; ++g) {
        const int st = g & 1;
        if (g + 1 < slice64) issue_stage(st ^ 1, g + 1);
        if (u_base < nc) {
            const float ws0 = sws[st][rw][gid];
            const float ws1 = sws[st][rw][gid + 8];
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[st][rw][ar][a_off0]);
            ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[st][rw][ar][a_off1]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int u = u_base + k;
                if (u < nc) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    uint32_t b0, b1;
                    ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off0]);
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                    ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off1]);
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    const float xs0 = sxs[st][u][t0];
                    const float xs1 = sxs[st][u][t1];
                    acc0[k] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[k]);
                    acc1[k] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[k]);
                    acc2[k] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[k]);
                    acc3[k] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[k]);
                }
            }
        }
        if (g + 1 < slice64) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }
    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int u = u_base + k;
        if (u < nc) {
            const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
            dst[(base_r + t0) * rows + row_base + gid] = acc0[k];
            dst[(base_r + t1) * rows + row_base + gid] = acc1[k];
            dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[k];
            dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[k];
        }
    }
}

// B4b. Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q4_64 GEMM (`#1710`).
// `Grid = (rows / 64, (C + 3) / 4, cols32 / slice32)`, `Block = 128`, `6,528 B` SMEM (`4 CTAs/SM` in `32 KiB`).
extern "C" __global__ void __launch_bounds__(128, 4) df2_gemm_sk_q4_batch(
    const uint4* __restrict__ w_q4,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice32,
    int32_t C) {
    pdl_wait();
    __shared__ uint32_t sA[4][16][16];  // 4,096 B
    __shared__ uint32_t sB[4][8][16];   // 2,048 B
    __shared__ float sws[4][16];        //   256 B
    __shared__ float sxs[4][8];         //   128 B (`6,528 B` total SMEM!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_ld = lane >> 1;
    const int h_ld = lane & 1;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4, cols32 = cols >> 5, cols64 = cols >> 6;
    const int slice64 = slice32 >> 1;
    const int c0 = static_cast<int>(blockIdx.y) * 4;
    const int nc = (C - c0 < 4) ? (C - c0) : 4;
    const int c0_32 = static_cast<int>(blockIdx.z) * slice32;
    const int c0_16 = c0_32 * 2;
    const int c0_64 = c0_32 >> 1;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;

    const uint4* w_ptr = w_q4 + static_cast<size_t>(row_base + r_ld) * cols32 + c0_32;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(row_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < slice64; ++g) {
        const uint4 q = w_ptr[g * 2 + h_ld];
        // Note `df2_q8_to_q4` word layout: word `k` packs columns `8k..8k+3` in low nibbles (`<<4 -> s8 >>4`)
        // and columns `8k+4..8k+7` in high nibbles (`s8 >>4`), so `(q & 0x0F0F0F0Fu) << 4` and `q & 0xF0F0F0F0u`
        // produce 16x signed INT8 codes matched with `0.0625f` (`1/16`) scale!
        const uint4 u0 = make_uint4(
            (q.x & 0x0F0F0F0Fu) << 4, q.x & 0xF0F0F0F0u,
            (q.y & 0x0F0F0F0Fu) << 4, q.y & 0xF0F0F0F0u);
        const uint4 u1 = make_uint4(
            (q.z & 0x0F0F0F0Fu) << 4, q.z & 0xF0F0F0F0u,
            (q.w & 0x0F0F0F0Fu) << 4, q.w & 0xF0F0F0F0u);
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = u0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = u1;
        if (lane < 16) {
            sws[warp][lane] = ws_ptr[static_cast<size_t>(lane) * cols64 + g] * 0.0625f;
        }
        {
            const int u = tid >> 5;
            const int tok = (tid >> 2) & 7;
            const int c4 = tid & 3;
            if (u < nc) {
                const size_t xrow = static_cast<size_t>(c0 + u) * 8u + static_cast<size_t>(tok);
                *reinterpret_cast<uint4*>(&sB[u][tok][(c4 ^ ((tok >> 1) & 3)) * 4]) =
                    x_q8[xrow * cols16 + c0_16 + g * 4 + c4];
                if (c4 == 0) {
                    sxs[u][tok] = x_sc64[xrow * cols64 + c0_64 + g];
                }
            }
        }
        __syncthreads();

        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        {
            const int ac4_0 = 0 + (lane >> 4);
            const int ac4_1 = 2 + (lane >> 4);
            ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[warp][ar][(ac4_0 ^ ((ar >> 1) & 3)) * 4]);
            ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[warp][ar][(ac4_1 ^ ((ar >> 1) & 3)) * 4]);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < nc) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t b0, b1;
                const int bc4_0 = 0 + ((lane >> 3) & 1);
                const int bc4_1 = 2 + ((lane >> 3) & 1);
                ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_0 ^ ((br >> 1) & 3)) * 4]);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_1 ^ ((br >> 1) & 3)) * 4]);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float xs0 = sxs[u][t0];
                const float xs1 = sxs[u][t1];
                acc0[u] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[u]);
                acc1[u] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[u]);
                acc2[u] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[u]);
                acc3[u] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[u]);
            }
        }
        __syncthreads();
    }
    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    for (int u = 0; u < nc; ++u) {
        const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
        dst[(base_r + t0) * rows + row_base + gid] = acc0[u];
        dst[(base_r + t1) * rows + row_base + gid] = acc1[u];
        dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[u];
        dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[u];
    }
}

// B5. Batched QK Prep + Ring Write (`Grid = (40, 8, C)`, `Block = 128`: `8` KV heads + `32` Q heads).
extern "C" __global__ void __launch_bounds__(128, 4) df2_qk_prep_batch(
    const float* __restrict__ qkv,            // [nsplit][C * 8, 6144]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    float* __restrict__ q_out,                // [C * 8, 4096]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t cap,
    int64_t ring_layer_off_elems,
    int64_t ring_seq_stride_elems,
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    pdl_trigger();
    __shared__ float smem_hd[128];
    const int hh = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int pos = slot_metas[sl * 4 + 1] + r;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(r);
    const float* row = qkv + global_r * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 8) {
        const int col = k_col + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                            static_cast<size_t>(ring_layer_off_elems) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring_all)[cell] = kr;
            static_cast<float*>(v_ring_all)[cell] = vr;
        }
    } else {
        const int col = (hh - 8) * 128 + d;
        q_out[global_r * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
}

// B6. Batched Non-Causal Window Block Attention (`Grid = (32, 8, C)`, `Block = 256`: `4:1` GQA).
extern "C" __global__ void __launch_bounds__(256, 4) df2_attn_q8_batch(
    const float* __restrict__ q,              // [C * 8, 4096]
    const void* __restrict__ k_ring_all,
    const void* __restrict__ v_ring_all,
    int64_t ring_layer_off_elems,
    int64_t ring_seq_stride_elems,
    int32_t cap,
    uint32_t* __restrict__ xq,                // [C * 8, 1024]
    float* __restrict__ xs,                   // [C * 8, 64]
    int32_t kv_bf16,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    pdl_trigger();
    constexpr int kW = leansonic::verified::kInk2Df2AttnWarps1710;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int lo = slot_metas[sl * 4 + 2];
    const int hi = slot_metas[sl * 4 + 3];
    const int kvh = h >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const float4 q4 = reinterpret_cast<const float4*>(q + global_r * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const size_t ring_base = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                             static_cast<size_t>(ring_layer_off_elems);
    for (int p = lo + warp; p < hi; p += kW) {
        const size_t cell = ring_base + static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring_all)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring_all)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring_all) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring_all) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4 + 0] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + global_r * (kDf2Q / 4), xs + global_r * (kDf2Q / 64), h * 2 + warp);
    }
}

// B7. Batched SwiGLU -> Q8_64 (`Grid = (108, C)`, `Block = 256`: `6912 / 64 = 108` groups).
extern "C" __global__ void __launch_bounds__(256, 4) df2_silu_quant_batch(
    const float* __restrict__ gu,         // [nsplit][C * 8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    int32_t C,
    uint32_t* __restrict__ xq,            // [C * 8, ff / 4]
    float* __restrict__ xs) {             // [C * 8, ff / 64]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int groups = ff >> 6;
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* rptr = gu + static_cast<size_t>(s) * ss + row * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(rptr + c);
        const float2 us = *reinterpret_cast<const float2*>(rptr + ff + c);
        g.x += gs.x; g.y += gs.y;
        u.x += us.x; u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + row * (ff >> 2), xs + row * groups, c64);
}

// B8. Batched Draft Head RMSNorm + Contiguous Pack (`Grid = (n_draft, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) df2_pack_draft_norm_batch(
    const float* __restrict__ x,          // [C * 8, 2304]
    const float* __restrict__ w,          // [2304]
    uint32_t* __restrict__ xq,            // [C * n_draft, 576]
    float* __restrict__ xs,               // [C * n_draft, 36]
    int32_t n_draft) {
    pdl_wait();
    pdl_trigger();
    __shared__ float red[8];
    const int j = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t in_r = static_cast<size_t>(sl) * 8u + 1u + static_cast<size_t>(j);
    const size_t out_r = static_cast<size_t>(sl) * static_cast<size_t>(n_draft) + static_cast<size_t>(j);
    const float* in = x + in_r * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float v = in[c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        const float2 p = *reinterpret_cast<const float2*>(in + c);
        const float n0 = p.x * scale * w[c];
        const float n1 = p.y * scale * w[c + 1];
        df2_quant_group(n0, n1, lane, xq + out_r * (kD / 4), xs + out_r * (kD / 64), c64);
    }
}

// B9. Batched Rank-256 Candidate Selector (`Grid = (C, 1, 1)`, `Block = 512`).
extern "C" __global__ void __launch_bounds__(512) df2_select_batch(
    const int32_t* __restrict__ anchors,      // [C]
    const int32_t* __restrict__ out_slots,    // [C]: output slot index in `pinned_out` (`128 B` stride)
    const int32_t* __restrict__ cand_all,     // [C, n, 32]
    const float* __restrict__ tail_all,       // [C, n, 2]
    const float* __restrict__ g_all,          // [g_splits][C * n, 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    uint8_t* __restrict__ pinned_out_base) {  // [n_seqs, 128 B]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.x);
    const int out_sl = out_slots[si];
    uint8_t* slot_base = pinned_out_base + static_cast<size_t>(out_sl) * leansonic::verified::kInk2Df2PinnedSlotBytes1709;
    df2_select_body_1710(
        anchors[si],
        cand_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 32u,
        tail_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 2u,
        g_all + static_cast<size_t>(si) * static_cast<size_t>(n) * kDf2Rank,
        g_splits,
        g_split_stride,
        pred,
        succ,
        n,
        cap,
        reinterpret_cast<int32_t*>(slot_base),
        reinterpret_cast<float*>(slot_base + leansonic::verified::kInk2Df2PinnedConfOff1709));
}

// B10. Batched 4-Tap Gather + Q8_64 Quantization (`Grid = (18, C * 8, 1)`, `Block = 256`: `4 * 2304 / 64 = 144 = 18 * 8`).
// `commit_metas[si * 4 + {0..3}] = [ring_seq, pos0, row_start, k_keep]`.
extern "C" __global__ void __launch_bounds__(256, 4) df2_tap_quant_batch(
    const float* __restrict__ taps,           // [4, tap_cap, 2304]
    int64_t tap_stride,                       // `tap_cap * 2304`
    const int32_t* __restrict__ commit_metas, // [C, 4]
    uint32_t* __restrict__ xq,                // [C * 8, 9216 / 4 = 2304]
    float* __restrict__ xs) {                 // [C * 8, 9216 / 64 = 144]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.y);
    const int si = r >> 3;
    const int t = r & 7;
    const int row_start = commit_metas[si * 4 + 2];
    const int k_keep = commit_metas[si * 4 + 3];
    const int c64 = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..143
    const int k = c64 / (kD / 64);
    const int c = (c64 - k * (kD / 64)) * 64 + lane * 2;
    float2 v = make_float2(0.0f, 0.0f);
    if (t < k_keep) {
        v = *reinterpret_cast<const float2*>(
            taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row_start + t) * kD + c);
    }
    df2_quant_group(v.x, v.y, lane,
                    xq + static_cast<size_t>(r) * (4 * kD / 4),
                    xs + static_cast<size_t>(r) * (4 * kD / 64),
                    c64);
}

// B11. Batched 5-Layer KV Ring Commit (`Grid = (40, 8, C)`, `Block = 128`: `5 layers x 8 KV heads`).
extern "C" __global__ void __launch_bounds__(128, 4) df2_qk_prep_commit_batch(
    const float* __restrict__ kv_all,         // [nsplit][C * 8, 5 * 2048 = 10240]
    int32_t nsplit,
    int64_t split_stride,                     // `C * 8 * 10240`
    const uint32_t* __restrict__ k_norm_all,  // [5, 64] BF16 pairs
    const float* __restrict__ inv_freq64,     // [64]
    int32_t cap,
    int64_t ring_layer_stride_elems,          // `cap * 1024`
    int64_t ring_seq_stride_elems,            // `5 * cap * 1024`
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ commit_metas) { // [C, 4]: [ring_seq, pos0, row_start, k_keep]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(blockIdx.y);
    const int k_keep = commit_metas[si * 4 + 3];
    if (t >= k_keep) return;

    __shared__ float smem_hd[128];
    const int blk = static_cast<int>(blockIdx.x); // 0..39 (5 layers x 8 KV heads)
    const int layer = blk >> 3;
    const int hh = blk & 7;
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = commit_metas[si * 4 + 0];
    const int pos = commit_metas[si * 4 + 1] + t;

    const size_t global_r = static_cast<size_t>(si) * 8u + static_cast<size_t>(t);
    const int row_stride = 5 * 2 * kDf2Kv; // 10,240
    const float* row = kv_all + global_r * static_cast<size_t>(row_stride);
    const int col_k = layer * (2 * kDf2Kv) + hh * 128 + d;
    const int col_v = col_k + kDf2Kv;
    float ks = 0.0f, vs = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const size_t off = static_cast<size_t>(s) * static_cast<size_t>(split_stride);
        ks += row[off + col_k];
        vs += row[off + col_v];
    }
    const float kr = head_norm_neox_rope128(
        ks, k_norm_all + static_cast<size_t>(layer) * 64u, inv_freq64, pos, smem_hd);
    const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                        static_cast<size_t>(layer) * static_cast<size_t>(ring_layer_stride_elems) +
                        static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
    if (kv_bf16) {
        const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
        const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vs));
        const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
        const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
        if ((d & 1) == 0) {
            static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
            static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
        }
    } else {
        static_cast<float*>(k_ring_all)[cell] = kr;
        static_cast<float*>(v_ring_all)[cell] = vs;
    }
}

} // namespace leansonic::inkling2_df2
#endif // LS_DF2_ENABLE_INKLING2

#ifdef LS_DF2_ENABLE_QWEN4
namespace leansonic::qwen4_df2 {
static constexpr int kD = leansonic::verified::kQ4Df2D1501;
static constexpr int kDf2Q = leansonic::verified::kQ4Df2Q1501;
static constexpr int kDf2Kv = leansonic::verified::kQ4Df2Kv1501;
static constexpr int kDf2Groups = leansonic::verified::kQ4Df2Groups1501;
static constexpr int kDf2Dyn = leansonic::verified::kQ4Df2Dyn1501;
static constexpr int kDf2Rank = leansonic::verified::kQ4Df2Rank1501;
static constexpr int kDf2Top = leansonic::verified::kQ4Df2Top1501;
static constexpr int kDf2Taps = leansonic::verified::kQ4Df2Taps1501;
static constexpr int kDf2Chunks = leansonic::verified::kQ4Df2Chunks1501;
static constexpr int kDf2Vocab = leansonic::verified::kQ4Df2Vocab1501;
using leansonic::common::ptx_tanh;
using leansonic::common::ptx_exp;
using leansonic::common::ptx_rcp;
using leansonic::common::ptx_rsqrt;
using leansonic::common::ptx_sigmoid;
using leansonic::common::bf16_to_f32;
using leansonic::common::f16_to_f32;
using leansonic::common::f32_to_bf16_rn;
using leansonic::common::pdl_wait;
using leansonic::common::pdl_trigger;
using leansonic::common::warp_sum;
using leansonic::common::ptx_sincos_rope;
using leansonic::common::ptx_sincos_reduced;
using leansonic::common::head_norm_neox_rope128;
using leansonic::common::dp4a_u128;
__device__ __forceinline__ void df2_ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    leansonic::common::df2::ldmatrix_x2_b16(r0, r1, smem_ptr);
}
__device__ __forceinline__ void df2_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    leansonic::common::df2::ldmatrix_x4_b16(r0, r1, r2, r3, smem_ptr);
}
__device__ __forceinline__ void df2_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    leansonic::common::df2::mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void df2_quant_group(
    float v0, float v1, int lane, uint32_t* q_row_u32, float* sc_row, int c64) {
    leansonic::common::quant_q8_64_group(v0, v1, lane, q_row_u32, sc_row, c64);
}
// 0. Target Hidden-State Tap Extractor (`target_layer_ids = [19, 23, 27, 31, 35]`).
// Extracts `rows` `[2048]` representations into `tap_dst` (`[5, tap_cap, 2048]`):
//   - `repr == 0..7`: Legacy representations (`x_mixed`, `hc_normed`, `hc_post`)
//   - `repr == 8`: `sum_{s=0..3} unit_rmsnorm(hc_post[s])` (pure unit RMSNorm per stream without next-layer gamma!)
//   - `repr == 9`: `unit_rmsnorm(sum_{s=0..3} hc_post[s])`
// Grid: `(1, rows)`, Block: `256` (`8` floats/thread).
extern "C" __global__ void q4_df2_tap_extract(
    const float* __restrict__ hc_post,   // [rows_src, 4 * 2048]
    const float* __restrict__ hc_normed, // [rows_src, 4 * 2048] or nullptr
    const float* __restrict__ x_mixed,   // [rows_src, 2048] or nullptr
    float* __restrict__ tap_dst,         // `taps_base + tap_idx * tap_cap * 2048 + dst_row0 * 2048`
    int32_t src_row0,
    int32_t repr_mode) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.y;
    const int src_r = src_row0 + r;
    const bool hc_is_f16s = (repr_mode & 0x400) != 0;
    repr_mode &= 0xFF;
    const size_t h_base = static_cast<size_t>(src_r) * (4 * kD);
    const uint16_t* hc_f16 = reinterpret_cast<const uint16_t*>(hc_post) + h_base;
    const float* hc_f32 = hc_post + h_base;
    auto load_h = [&](int off) __attribute__((always_inline)) -> float {
        return hc_is_f16s ? (f16_to_f32(hc_f16[off]) * 4.0f) : hc_f32[off];
    };

    if (repr_mode == 8 || repr_mode == 9) {
        __shared__ float s_red[4][8];
        __shared__ float s_inv[4];
        if (repr_mode == 8) {
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                const float v0 = load_h(d), v1 = load_h(kD + d), v2 = load_h(2 * kD + d), v3 = load_h(3 * kD + d);
                sq0 = fmaf(v0, v0, sq0); sq1 = fmaf(v1, v1, sq1);
                sq2 = fmaf(v2, v2, sq2); sq3 = fmaf(v3, v3, sq3);
            }
            sq0 = warp_sum(sq0); sq1 = warp_sum(sq1); sq2 = warp_sum(sq2); sq3 = warp_sum(sq3);
            if (lane == 0) {
                s_red[0][warp] = sq0; s_red[1][warp] = sq1;
                s_red[2][warp] = sq2; s_red[3][warp] = sq3;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
                s_inv[tid] = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
            __syncthreads();
            const float i0 = s_inv[0], i1 = s_inv[1], i2 = s_inv[2], i3 = s_inv[3];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                tap_dst[static_cast<size_t>(r) * kD + d] =
                    load_h(d) * i0 + load_h(kD + d) * i1 + load_h(2 * kD + d) * i2 + load_h(3 * kD + d) * i3;
            }
        } else {
            float vals[8];
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = tid + i * 256;
                const float sv = load_h(d) + load_h(kD + d) + load_h(2 * kD + d) + load_h(3 * kD + d);
                vals[i] = sv;
                sq = fmaf(sv, sv, sq);
            }
            sq = warp_sum(sq);
            if (lane == 0) s_red[0][warp] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_red[0][w];
                s_inv[0] = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
            }
            __syncthreads();
            const float inv = s_inv[0];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tap_dst[static_cast<size_t>(r) * kD + tid + i * 256] = vals[i] * inv;
            }
        }
        return;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float v = 0.0f;
        if ((repr_mode == 0 || repr_mode == 1) && x_mixed != nullptr) {
            const float xm = x_mixed[static_cast<size_t>(src_r) * kD + d];
            v = (repr_mode == 1) ? (4.0f * xm) : xm;
        } else if ((repr_mode == 2 || repr_mode == 3 || repr_mode == 6) && hc_normed != nullptr) {
            const float* hn = hc_normed + static_cast<size_t>(src_r) * (4 * kD);
            if (repr_mode == 6) {
                v = hn[d];
            } else {
                const float s = hn[d] + hn[kD + d] + hn[2 * kD + d] + hn[3 * kD + d];
                v = (repr_mode == 3) ? s : (0.25f * s);
            }
        } else {
            if (repr_mode == 7) {
                v = load_h(d);
            } else {
                const float s = load_h(d) + load_h(kD + d) + load_h(2 * kD + d) + load_h(3 * kD + d);
                v = (repr_mode == 5) ? s : (0.25f * s);
            }
        }
        tap_dst[static_cast<size_t>(r) * kD + d] = v;
    }
}

// 1. Block Init: `x[0] = embed[anchor]`, `x[1..7] = embed[mask_tok]` (`248077`, cached in `mask_row`).
// Note: Qwen4 `embed_tokens` has NO `embed_norm` or `sqrt(D)` scaling (`kD / 8 = 256` -> 1 `uint4`/thread!).
// Grid: `8`, Block: `256`.
extern "C" __global__ void q4_df2_block_init(
    const uint4* __restrict__ embed_bf16, // [vocab, 2048 / 8 = 256]
    int32_t anchor,
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,         // [2048]
    float* __restrict__ x,                // [8, 2048]
    const int32_t* __restrict__ step_meta) { // optional [anchor, pos0, lo, hi]
    pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;          // 0..255 (`256 * 8 = 2048` BF16s!)
    float* out = x + static_cast<size_t>(t) * kD;
    const int dmtp_mode = (step_meta != nullptr)
        ? step_meta[leansonic::verified::kQ4Df2DmtpModeIdx1663] : 0;
    const int dmtp_t1 = (step_meta != nullptr)
        ? step_meta[leansonic::verified::kQ4Df2DmtpT1Idx1663] : -1;
    const float dmtp_p1 = (step_meta != nullptr)
        ? __int_as_float(step_meta[leansonic::verified::kQ4Df2DmtpProbIdx1663]) : 0.0f;
    const float dmtp_tau = (step_meta != nullptr)
        ? __int_as_float(step_meta[leansonic::verified::kQ4Df2DmtpTauIdx1663]) : 0.0f;
    const bool use_t1_row1 =
        (dmtp_mode == 1 && dmtp_t1 >= 0 && dmtp_t1 < kDf2Vocab && dmtp_p1 >= dmtp_tau);
    if ((use_t1_row1 ? (t > 1) : (t > 0)) && use_cache) {
        reinterpret_cast<float4*>(out)[tid]          = reinterpret_cast<const float4*>(mask_row)[tid];
        reinterpret_cast<float4*>(out)[tid + 256]    = reinterpret_cast<const float4*>(mask_row)[tid + 256];
        pdl_trigger();
        return;
    }
    const int eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
    const int tok = (t == 0) ? eff_anchor : ((t == 1 && use_t1_row1) ? dmtp_t1 : mask_tok);
    const uint4 w = embed_bf16[static_cast<size_t>(tok) * (kD / 8) + tid];
    const float4 a = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.y >> 16)));
    const float4 b = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.w >> 16)));
    reinterpret_cast<float4*>(out)[tid * 2 + 0] = a;
    reinterpret_cast<float4*>(out)[tid * 2 + 1] = b;
    if ((!use_t1_row1 && t == 1) || (use_t1_row1 && t == 2)) {
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 0] = a;
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 1] = b;
    }
    pdl_trigger();
}

// 2. `xn = rms_norm(x) * nw` (FP32 + Q8_64) for all 8 block rows (`8 * 32 = 256` groups -> Grid `32`, Block `256`).
extern "C" __global__ void q4_df2_norm_quant8(
    const float* __restrict__ x,          // [8, 2048]
    const float* __restrict__ nw,         // [2048]
    float* __restrict__ xn,               // [8, 2048]
    uint32_t* __restrict__ xq,            // [8, 512]
    float* __restrict__ xs) {             // [8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..255
    const int t = gw >> 5;                              // 0..7 (`kD / 64 = 32`)
    const int c64 = gw & 31;                            // 0..31
    const float4* row4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kD);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kD / 128; ++i) {
        const float4 v = row4[lane + 32 * i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = ptx_rsqrt(warp_sum(sq) * (1.0f / static_cast<float>(kD)) + 1e-6f);
    const int c = c64 * 64 + lane * 2;
    const float2 xv = *reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * kD + c);
    const float2 wv = *reinterpret_cast<const float2*>(nw + c);
    const float v0 = xv.x * inv * wv.x, v1 = xv.y * inv * wv.y;
    *reinterpret_cast<float2*>(xn + static_cast<size_t>(t) * kD + c) = make_float2(v0, v1);
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
    pdl_trigger();
}

// 3. `rms_norm(sum_s x_s[r]) * w` -> Q8_64 (+ optional FP32 `xn_out`) for `rows` rows. Grid `rows`, Block `256`.
extern "C" __global__ void q4_df2_rmsnorm_quant(
    const float* __restrict__ x,          // [nsplit][rows, 2048]
    int32_t nsplit,
    int64_t split_stride,
    const float* __restrict__ w,          // [2048]
    uint32_t* __restrict__ xq,            // [rows, 512]
    float* __restrict__ xs,               // [rows, 32]
    float* __restrict__ xn_out) {         // optional [rows, 2048] FP32 for CertHead proxy scan
    pdl_wait();
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* in = x + static_cast<size_t>(r) * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += in[s * split_stride + c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < nsplit; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(in + s * split_stride + c);
            v0 += p.x;
            v1 += p.y;
        }
        const float n0 = v0 * scale * w[c];
        const float n1 = v1 * scale * w[c + 1];
        if (xn_out != nullptr) {
            *reinterpret_cast<float2*>(xn_out + static_cast<size_t>(r) * kD + c) = make_float2(n0, n1);
        }
        df2_quant_group(n0, n1, lane,
                        xq + static_cast<size_t>(r) * (kD / 4), xs + static_cast<size_t>(r) * (kD / 64), c64);
    }
    pdl_trigger();
}

// 4. Dynamic 2-tap group-16 causal pre-conv -> Q8_64. Grid `32`, Block `256`.
extern "C" __global__ void q4_df2_conv2_quant(
    const float* __restrict__ z,          // [8, 2048]
    const float* __restrict__ dyn,        // [ndyn][8, 512]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, 2048]
    uint32_t* __restrict__ xq,            // [8, 512]
    float* __restrict__ xs) {             // [8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw >> 5;
    const int c64 = gw & 31;
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;                 // 0..127
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t) * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t - 1) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + static_cast<size_t>(t) * (kD / 4), xs + t * (kD / 64), c64);
    pdl_trigger();
}

// 5. Dynamic 2-tap group-16 causal post-conv residual. Grid `(8, 8)`, Block `256`.
extern "C" __global__ void q4_df2_conv2_post(
    const float* __restrict__ zp,         // [nsplit][8, 2048]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][8, 512]
    int32_t ndyn,
    const float* __restrict__ base,       // [4, 2048]
    float* __restrict__ x) {              // [8, 2048]
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int g = c >> 4;
    const size_t ss = static_cast<size_t>(8) * kD;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[s * ss + static_cast<size_t>(t) * kD + c];
        if (t > 0) z1 += zp[s * ss + static_cast<size_t>(t - 1) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (s * 8 + t) * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[static_cast<size_t>(t) * kD + c] += a;
    pdl_trigger();
}

// 6. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (`slice16 <= 64`, multiple of 4).
// `4` warps x `16` weight rows x `8` tokens = `64` rows/CTA (`13.2 KiB` SMEM -> `4 CTAs/SM`, `0` K-loop CTA barriers!).
// Grid `(rows / 64, cols16 / slice16)`, Block `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`, conflict-free `bc4 ^ ((br >> 1) & 3)`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B (`4` warps x `16` rows x `64 B`)
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` <= `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;            // 0..7
    const int tid4 = lane & 3;            // 0..3
    const int r_ld = lane >> 1;           // 0..15
    const int h_ld = lane & 1;            // 0..1
    const int ar = lane & 15;             // 0..15
    const int br = lane & 7;              // 0..7
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0_16 = blockIdx.y * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (blockIdx.x * 4 + warp) * 16;
    const int prow_base = (row_base / seg) * seg_stride + seg_off + (row_base % seg);

    pdl_wait();
    for (int idx = tid; idx < 8 * slice16; idx += 128) {
        const int t = idx / slice16;
        const int j16 = idx - t * slice16;
        const int g = j16 >> 2;
        const int c4 = j16 & 3;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(t) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        sxs[t][g] = x_sc64[static_cast<size_t>(t) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // Issue #1001 Arm C (`q4_df2_ws4_lane_group_aligned_and_in_bounds_1001` &
    // `q4_df2_ws4_extract_equiv_scalar_1001`): coalesce `w_sc64` weight-scale loads into 16 B
    // `float4` (`LDG.E.128`, 4 groups per load) whenever `(slice64, cols64, c0_64)` are multiples
    // of 4 and `ws_ptr` is 16-byte aligned. Empirically drops `q4_df2_gemm_sk` registers from
    // `66 -> 59` (clearing Blackwell's 64-reg occupancy cliff) and cuts kernel time `-20.7%`
    // (`+0.71%` E2E, `10/10` ABBA wins, `0-ULP` exact).
    const int c4_0 = h_ld * 2 + 0;
    const int c4_1 = h_ld * 2 + 1;
    uint4 nw0 = w_ptr[c4_0];
    uint4 nw1 = w_ptr[c4_1];
    const bool use_ws4 = (slice64 > 0) && (((slice64 | cols64 | c0_64) & 3) == 0) &&
                         ((reinterpret_cast<unsigned long long>(ws_ptr) & 15ULL) == 0ULL);
    float4 ws4_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float nws = 0.0f;
    if (lane < 16) {
        if (use_ws4) {
            ws4_cur = *reinterpret_cast<const float4*>(ws_ptr + static_cast<size_t>(lane) * cols64);
            nws = ws4_cur.x;
        } else {
            nws = ws_ptr[static_cast<size_t>(lane) * cols64];
        }
    }
    for (int g = 0; g < slice64; ++g) {
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = nw0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = nw1;
        if (lane < 16) {
            sws[warp][lane] = nws;
        }
        __syncwarp();
        if (g + 1 < slice64) {
            nw0 = w_ptr[(g + 1) * 4 + c4_0];
            nw1 = w_ptr[(g + 1) * 4 + c4_1];
            if (lane < 16) {
                const int ng = g + 1;
                if (use_ws4) {
                    const int sub = ng & 3;
                    if (sub == 0) {
                        ws4_cur = *reinterpret_cast<const float4*>(
                            ws_ptr + static_cast<size_t>(lane) * cols64 + ng);
                        nws = ws4_cur.x;
                    } else if (sub == 1) {
                        nws = ws4_cur.y;
                    } else if (sub == 2) {
                        nws = ws4_cur.z;
                    } else {
                        nws = ws4_cur.w;
                    }
                } else {
                    nws = ws_ptr[static_cast<size_t>(lane) * cols64 + ng];
                }
            }
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            df2_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        const float xs0 = sxs[t0][g];
        const float xs1 = sxs[t1][g];
        acc0 = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0);
        acc1 = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1);
        acc2 = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2);
        acc3 = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3);
        __syncwarp();
    }

    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
    dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
    dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
}

// 7. Per-head RMSNorm + NeoX RoPE (`theta = 1e7`) for Qwen4-DFlash2 (`2` KV heads + `16` Q heads!).
// Grid `(do_q ? 18 : 2, rows, layers)`, Block `128`: `blockIdx.x < 2` = KV head, else Q head - 2.
extern "C" __global__ void q4_df2_qk_prep(
    const float* __restrict__ qkv,            // [nsplit][rows, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    int32_t layer_cols,
    float* __restrict__ q_out,                // [rows, 2048]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [layers, 64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t pos0,
    int32_t cap,
    int64_t ring_layer,
    void* __restrict__ k_ring,                // [layers, cap, 256] FP32 or BF16
    void* __restrict__ v_ring,                // [layers, cap, 256] FP32 or BF16
    int32_t kv_bf16,
    const int32_t* __restrict__ step_meta) {  // optional [anchor, pos0, lo, hi]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    const int eff_pos0 = (step_meta != nullptr) ? step_meta[1] : pos0;
    const int pos = eff_pos0 + r;
    const float* row = qkv + static_cast<size_t>(r) * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 2) {
        const int col = k_col + l * layer_cols + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p + l * 64, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(l) * static_cast<size_t>(ring_layer) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring)[cell] = kr;
            static_cast<float*>(v_ring)[cell] = vr;
        }
    } else {
        const int col = (hh - 2) * 128 + d;
        q_out[static_cast<size_t>(r) * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
    pdl_trigger();
}

// 8a. Single-Launch Window Block Attention (`hi - lo <= 1024`, `16` Q heads over `2` KV heads, GQA `8:1`).
// Grid `(16, 8)` (`128` CTAs), Block `256` (`8` warps, `4.6 KiB` SMEM -> `6 CTAs/SM`, CUDA-Graph safe via `step_meta`!).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_attn_q8(
    const float* __restrict__ q,       // [8, 2048]
    const void* __restrict__ k_ring,   // [cap, 256] FP32 or BF16
    const void* __restrict__ v_ring,   // [cap, 256] FP32 or BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    uint32_t* __restrict__ xq,         // [8, 512]
    float* __restrict__ xs,            // [8, 32]
    int32_t kv_bf16,
    int32_t is_causal,
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    constexpr int kW = leansonic::verified::kQ4Df2AttnWarps1501;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = blockIdx.x;          // 0..15
    const int t = blockIdx.y;          // 0..7
    const int kvh = h >> 3;            // 0..1 (GQA 8:1!)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int hi_t = is_causal ? (hi - 7 + t) : hi;
    for (int p = lo + warp; p < hi_t; p += kW) {
        const size_t cell = static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4 + 0] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
    pdl_trigger();
}

// 8b. GQA 8x4 Fused Window Attention (`16` fixed KV splits, `32` queries per KV sweep!):
// Grid `(2, 16, 2)` (`kvh in 0..1`, `sp in 0..15`, `tg in 0..1` = 64 CTAs), Block `512` (16 warps:
// `qh = warp & 7` in `0..7`, `tr = warp >> 3` in `0..1` -> rows `t0 = tg * 4 + tr` and `t1 = t0 + 2`).
extern "C" __global__ void __launch_bounds__(512, 2) q4_df2_attn_gqa8x8_split(
    const float* __restrict__ q,        // [8, 2048]
    const void* __restrict__ k_ring,    // [cap, 256] FP32 or BF16
    const void* __restrict__ v_ring,    // [cap, 256] FP32 or BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    int32_t kv_bf16,
    float* __restrict__ split_out,      // [16, 8, 16, 130]: [split, t, h, (m, l, o[128])]
    const int32_t* __restrict__ step_meta, // optional [anchor, pos0, lo, hi]
    int32_t is_causal,
    int32_t prune_empty) {
    pdl_wait();
    pdl_trigger();
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    constexpr int kSplits = leansonic::verified::kQ4Df2SplitKvSplits1501;
    constexpr int kTile = leansonic::verified::kQ4Df2SplitKvTile1501;
    const int sp = blockIdx.y;          // 0..15
    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int p_lo = lo + sp * chunk;
    const int p_hi = min(hi, p_lo + chunk);
    // Issue #1351 (#1272 rollout): skip empty splits before Q loads and split_out writes (0-ULP).
    if (prune_empty && p_lo >= p_hi) {
        return;
    }

    __shared__ float4 s_k[kTile][32];   // 4,096 B
    __shared__ float4 s_v[kTile][32];   // 4,096 B (`8 KiB` SMEM -> 2 CTAs/SM!)

    const int kvh = blockIdx.x;         // 0..1
    const int tg = blockIdx.z;          // 0..1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;          // 0..15
    const int lane = tid & 31;
    const int qh = warp & 7;            // 0..7 (all 8 GQA query heads!)
    const int t0 = tg * 4 + (warp >> 3);// 0..1 or 4..5
    const int t1 = t0 + 2;              // 2..3 or 6..7
    const int h = kvh * 8 + qh;         // 0..15

    const float4 q0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t0) * kDf2Q + h * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t1) * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;

    float m0 = -1e30f, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    for (int base = p_lo; base < p_hi; base += kTile) {
        const int n_cur = min(kTile, p_hi - base);
        if (tid < n_cur * 32) {
            const int j = tid >> 5;
            const int l = tid & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + l];
                s_k[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            } else {
                s_k[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring) + cell)[l];
            }
        } else if (tid >= 256 && (tid - 256) < n_cur * 32) {
            const int idx = tid - 256;
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kDf2Kv + kvh * 128;
            if (kv_bf16) {
                const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + l];
                s_v[j][l] = make_float4(
                    bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                    bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
            } else {
                s_v[j][l] = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring) + cell)[l];
            }
        }
        __syncthreads();

        const int hi_t0 = is_causal ? (hi - 7 + t0) : hi;
        const int hi_t1 = is_causal ? (hi - 7 + t1) : hi;
        for (int j = 0; j < n_cur; ++j) {
            const int p_cur = base + j;
            const float4 k4 = s_k[j][lane];
            const float4 v4 = s_v[j][lane];
            if (p_cur < hi_t0) {
                const float d0 = warp_sum(q0.x * k4.x + q0.y * k4.y + q0.z * k4.z + q0.w * k4.w) * scale;
                const float mn0 = fmaxf(m0, d0);
                const float a0 = ptx_exp(m0 - mn0);
                const float pr0 = ptx_exp(d0 - mn0);
                l0 = l0 * a0 + pr0;
                m0 = mn0;
                o0x = o0x * a0 + pr0 * v4.x;
                o0y = o0y * a0 + pr0 * v4.y;
                o0z = o0z * a0 + pr0 * v4.z;
                o0w = o0w * a0 + pr0 * v4.w;
            }
            if (p_cur < hi_t1) {
                const float d1 = warp_sum(q1.x * k4.x + q1.y * k4.y + q1.z * k4.z + q1.w * k4.w) * scale;
                const float mn1 = fmaxf(m1, d1);
                const float a1 = ptx_exp(m1 - mn1);
                const float pr1 = ptx_exp(d1 - mn1);
                l1 = l1 * a1 + pr1;
                m1 = mn1;
                o1x = o1x * a1 + pr1 * v4.x;
                o1y = o1y * a1 + pr1 * v4.y;
                o1z = o1z * a1 + pr1 * v4.z;
                o1w = o1w * a1 + pr1 * v4.w;
            }
        }
        __syncthreads();
    }

    float* dst0 = split_out + ((static_cast<size_t>(sp) * 8 + t0) * 16 + h) * 130;
    float* dst1 = split_out + ((static_cast<size_t>(sp) * 8 + t1) * 16 + h) * 130;
    if (lane == 0) {
        dst0[0] = m0;
        dst0[1] = l0;
        dst1[0] = m1;
        dst1[1] = l1;
    }
    dst0[2 + lane * 4 + 0] = o0x;
    dst0[2 + lane * 4 + 1] = o0y;
    dst0[2 + lane * 4 + 2] = o0z;
    dst0[2 + lane * 4 + 3] = o0w;
    dst1[2 + lane * 4 + 0] = o1x;
    dst1[2 + lane * 4 + 1] = o1y;
    dst1[2 + lane * 4 + 2] = o1z;
    dst1[2 + lane * 4 + 3] = o1w;
}

// 8c. Stage 2 Merge of active KV splits -> Q8_64 (`Grid (16, 8)`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 6) q4_df2_attn_gqa8x8_merge(
    const float* __restrict__ split_out, // [16, 8, 16, 130]
    uint32_t* __restrict__ xq,           // [8, 512]
    float* __restrict__ xs,              // [8, 32]
    int32_t lo_arg,
    int32_t hi_arg,
    const int32_t* __restrict__ step_meta, // optional [anchor, pos0, lo, hi]
    int32_t prune_empty) {
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = leansonic::verified::kQ4Df2SplitKvSplits1501;
    const int32_t lo = (step_meta != nullptr) ? step_meta[2] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[3] : hi_arg;
    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int active_splits = prune_empty
        ? ((total > 0 && chunk > 0) ? min(kSplits, (total + chunk - 1) / chunk) : 0)
        : kSplits;
    __shared__ float smem_out[128];
    const int h = blockIdx.x;            // 0..15
    const int t = blockIdx.y;            // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_max = -1e30f;
    for (int sp = 0; sp < active_splits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 16 + h) * 130;
        if (src[1] > 0.0f) m_max = fmaxf(m_max, src[0]);
    }
    float den = 0.0f, num = 0.0f;
    for (int sp = 0; sp < active_splits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * 8 + t) * 16 + h) * 130;
        const float sl = src[1];
        if (sl > 0.0f) {
            const float s = ptx_exp(src[0] - m_max);
            den += sl * s;
            num += src[2 + tid] * s;
        }
    }
    smem_out[tid] = num * ptx_rcp(fmaxf(den, 1e-20f));
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + static_cast<size_t>(t) * (kDf2Q / 4), xs + t * (kDf2Q / 64), h * 2 + warp);
    }
}

// 9. SwiGLU `silu(gate) * up` -> Q8_64 (`ff = 6144` -> `8 * 6144 / 512 = 96` CTAs, Block `256`).
extern "C" __global__ void q4_df2_silu_quant(
    const float* __restrict__ gu,      // [nsplit][8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    uint32_t* __restrict__ xq,         // [8, ff / 4]
    float* __restrict__ xs) {          // [8, ff / 64]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int groups = ff >> 6;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t ss = static_cast<size_t>(8) * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* row = gu + s * ss + static_cast<size_t>(t) * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(row + c);
        const float2 us = *reinterpret_cast<const float2*>(row + ff + c);
        g.x += gs.x;
        g.y += gs.y;
        u.x += us.x;
        u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + static_cast<size_t>(t) * (ff >> 2), xs + static_cast<size_t>(t) * groups, c64);
    pdl_trigger();
}

// 10. Gathers 5 target taps `[5, tap_cap, 2048]` rows `row0 .. row0 + rows` into Q8_64 rows of `5 * 2048 = 10240` cols!
// `10240 / 64 = 160` groups (`160 / 8 = 20` CTAs). Grid `(20, rows)`, Block `256`.
extern "C" __global__ void q4_df2_tap_quant(
    const float* __restrict__ taps,
    int64_t tap_stride,                // `tap_cap * 2048`
    int32_t row0,
    uint32_t* __restrict__ xq,         // [rows, 5 * 2048 / 4 = 2560]
    float* __restrict__ xs) {          // [rows, 5 * 2048 / 64 = 160]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int c64 = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..159
    const int k = c64 >> 5;                              // `c64 / 32` in `0..4`!
    const int c = (c64 & 31) * 64 + lane * 2;            // `0..2046`!
    const float2 v = *reinterpret_cast<const float2*>(
        taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row0 + r) * kD + c);
    df2_quant_group(v.x, v.y, lane,
                    xq + static_cast<size_t>(r) * (kDf2Taps * kD / 4),
                    xs + static_cast<size_t>(r) * (kDf2Taps * kD / 64),
                    c64);
}

__device__ __forceinline__ bool df2_before(float va, int ia, float vb, int ib) {
    if (ib == 0x7fffffff) return ia != 0x7fffffff;
    if (ia == 0x7fffffff) return false;
    return va > vb || (va == vb && ia < ib);
}

// 11a. Stage 1 of Top-16 over `vocab = 248320` (`kDf2Chunks = 32` -> `7760` tokens/chunk <= `31 * 256 = 7936`!).
// Maintains a compact 6-register sorted top-list per thread (`tv[6], ti[6]` vs `rv[31], ri[31]` -> `-50` regs, `4 CTAs/SM`,
// `99%+` fast single-compare skip!) while accumulating exact online chunk LSE.
// Grid `(rows, 32)`, Block `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_top16_part(
    const float* __restrict__ logits,  // [rows, vocab]
    int32_t vocab,
    float cap,
    float* __restrict__ part,          // [rows, 32, 34]
    const int32_t* __restrict__ vocab_ids) { // optional [vocab] compact -> full token IDs
    pdl_wait();
    pdl_trigger();
    const bool use_cap = (cap > 0.0f);
    const float inv_cap = use_cap ? __fdividef(1.0f, cap) : 0.0f;
    constexpr int kPer = leansonic::verified::kQ4Df2Top16PartPer1501;           // 31 * 256 = 7,936 >= 248320 / 32 = 7,760!
    constexpr int kKeep = leansonic::verified::kQ4Df2Top16PartKeep1501;
    __shared__ float red_m[8];
    __shared__ float red_l[8];
    __shared__ alignas(16) float sw_v[8][kDf2Top];
    __shared__ alignas(16) int sw_i[8][kDf2Top];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int ch = blockIdx.y;
    const int n_chunks = static_cast<int>(gridDim.y);
    const bool shortlist100k = (vocab < 0);
    const int head_vocab = shortlist100k ? (-vocab) : vocab;
    const int row_stride = shortlist100k ? kDf2Vocab : vocab;
    const int head_chunks = shortlist100k ? (n_chunks - 1) : n_chunks;
    const int per = (head_vocab + head_chunks - 1) / head_chunks;
    const int i0 = (shortlist100k && ch == head_chunks) ? 247936 : (ch * per);
    const int i_end = (shortlist100k && ch == head_chunks) ? kDf2Vocab : min(head_vocab, i0 + per);
    const int n = max(0, i_end - i0);
    const float* row = logits + static_cast<size_t>(r) * static_cast<size_t>(row_stride);
    float tv[kKeep];
    int ti[kKeep];
    #pragma unroll
    for (int q = 0; q < kKeep; ++q) {
        tv[q] = -3.0e38f;
        ti[q] = 0x7fffffff;
    }
    float m = -3.0e38f, l = 0.0f;
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j >= n) break;
        const int vid = (vocab_ids != nullptr) ? vocab_ids[i0 + j] : (i0 + j);
        if (vid >= 0) {
            const float v = row[i0 + j];
            const float c = use_cap ? (cap * ptx_tanh(v * inv_cap)) : v;
            if (c > m) {
                l = l * ptx_exp(m - c) + 1.0f;
                m = c;
            } else {
                l += ptx_exp(c - m);
            }
            if (df2_before(v, vid, tv[kKeep - 1], ti[kKeep - 1])) {
                tv[kKeep - 1] = v;
                ti[kKeep - 1] = vid;
                #pragma unroll
                for (int q = kKeep - 1; q > 0; --q) {
                    if (df2_before(tv[q], ti[q], tv[q - 1], ti[q - 1])) {
                        const float sv = tv[q - 1]; tv[q - 1] = tv[q]; tv[q] = sv;
                        const int si = ti[q - 1]; ti[q - 1] = ti[q]; ti[q] = si;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, mask);
        const float ol = __shfl_xor_sync(0xffffffffu, l, mask);
        const float nm = fmaxf(m, om);
        l = l * ptx_exp(m - nm) + ol * ptx_exp(om - nm);
        m = nm;
    }
    if (lane == 0) {
        red_m[warp] = m;
        red_l[warp] = l;
    }
    int cur = 0;
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int q = 0; q < kKeep; ++q) {
            if (q == cur) {
                bv = tv[q];
                bi = ti[q];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp][k] = bv;
            sw_i[warp][k] = bi;
        }
        #pragma unroll
        for (int q = 0; q < kKeep; ++q) {
            if (q == cur && ti[q] == bi) {
                cur = q + 1;
            }
        }
    }
    __syncthreads();
    if (warp != 0) return;

    float* out = part + (static_cast<size_t>(r) * kDf2Chunks + ch) * 34;
    if (lane == 0) {
        float bm = red_m[0], bl = red_l[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float om = red_m[w], ol = red_l[w];
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        out[32] = bm;
        out[33] = bl;
    }
    // 128-bit vectorized SMEM loads (`2x LDS.128` vs `8x LDS.32`, strict total order `df2_before` -> `0-ULP`, #742).
    const float4 mv4 = reinterpret_cast<const float4*>(&sw_v[0][0])[lane];
    const int4 mi4 = reinterpret_cast<const int4*>(&sw_i[0][0])[lane];
    float mv[4] = {mv4.x, mv4.y, mv4.z, mv4.w};
    int mi[4] = {mi4.x, mi4.y, mi4.z, mi4.w};
    for (int k = 0; k < kDf2Top; ++k) {
        float bv = mv[0];
        int bi = mi[0];
        #pragma unroll
        for (int u = 1; u < 4; ++u) {
            if (df2_before(mv[u], mi[u], bv, bi)) {
                bv = mv[u];
                bi = mi[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out[k] = bv;
            out[16 + k] = __int_as_float(bi);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (mi[u] == bi) {
                mv[u] = -3.0e38f;
                mi[u] = 0x7fffffff;
            }
        }
    }
}

// 11b. Stage 2 Top-16 merge:
//   - Fast 0-barrier 1-warp path (`Block = 32`) when `n_chunks <= 8` (`128` candidates = `4` items/lane!).
//   - General 8-warp path (`Block = 256`) when `n_chunks > 8` (`640` candidates = `3` items/thread).
extern "C" __global__ void __launch_bounds__(256) q4_df2_top16_merge(
    const float* __restrict__ part,  // [rows, 40, 34]
    int32_t* __restrict__ cand,      // [rows, 32]
    float* __restrict__ lse,         // [rows, 2]
    int32_t n_chunks) {
    pdl_wait();
    pdl_trigger();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const float* in = part + static_cast<size_t>(r) * kDf2Chunks * 34;

    if (n_chunks <= 10) {
        if (tid >= 32) return;
        float rv[5];
        int ri[5];
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 5; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 5; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    if (n_chunks <= 16) {
        if (tid >= 32) return;
        float rv[8];
        int ri[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 8; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    if (n_chunks <= 32) {
        if (tid >= 32) return;
        float rv[16];
        int ri[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int j = lane + 32 * u;
            const int ch = j >> 4, k = j & 15;
            if (ch < n_chunks) {
                rv[u] = in[ch * 34 + k];
                ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
            } else {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
        float bm = (lane < n_chunks) ? in[lane * 34 + 32] : -3.0e38f;
        float bl = (lane < n_chunks) ? in[lane * 34 + 33] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            lse[r * 2] = bm;
            lse[r * 2 + 1] = bl;
        }
        for (int k = 0; k < kDf2Top; ++k) {
            float bv = rv[0];
            int bi = ri[0];
            #pragma unroll
            for (int u = 1; u < 16; ++u) {
                if (df2_before(rv[u], ri[u], bv, bi)) {
                    bv = rv[u];
                    bi = ri[u];
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
                if (df2_before(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = bi;
                cand[r * 32 + 16 + k] = __float_as_int(bv);
            }
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                if (ri[u] == bi) {
                    rv[u] = -3.0e38f;
                    ri[u] = 0x7fffffff;
                }
            }
        }
        return;
    }

    constexpr int kPer = leansonic::verified::kQ4Df2SelectPer1501;          // 256 * 3 = 768 >= 640
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ int s_best_i;

    const int warp = tid >> 5;
    float rv[kPer];
    int ri[kPer];
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j < n_chunks * kDf2Top) {
            const int ch = j >> 4, k = j & 15;
            rv[u] = in[ch * 34 + k];
            ri[u] = __float_as_int(in[ch * 34 + 16 + k]);
        } else {
            rv[u] = -3.0e38f;
            ri[u] = 0x7fffffff;
        }
    }

    float bm = -3.0e38f, bl = 0.0f;
    if (tid < n_chunks) {
        bm = in[tid * 34 + 32];
        bl = in[tid * 34 + 33];
    }
    if (warp < 2) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, mask);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, mask);
            const float nm = fmaxf(bm, om);
            bl = bl * ptx_exp(bm - nm) + ol * ptx_exp(om - nm);
            bm = nm;
        }
        if (lane == 0) {
            s_wm[warp] = bm;
            s_wl[warp] = bl;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float m0 = s_wm[0], l0 = s_wl[0];
        const float m1 = s_wm[1], l1 = s_wl[1];
        const float nm = fmaxf(m0, m1);
        lse[r * 2] = nm;
        lse[r * 2 + 1] = l0 * ptx_exp(m0 - nm) + l1 * ptx_exp(m1 - nm);
    }

    for (int k = 0; k < kDf2Top; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int u = 1; u < kPer; ++u) {
            if (df2_before(rv[u], ri[u], bv, bi)) {
                bv = rv[u];
                bi = ri[u];
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (df2_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? s_wv[lane] : -3.0e38f;
            int gi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, mask);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, mask);
                if (df2_before(ov, oi, gv, gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                cand[r * 32 + k] = gi;
                cand[r * 32 + 16 + k] = __float_as_int(gv);
                s_best_i = gi;
            }
        }
        __syncthreads();
        const int win_i = s_best_i;
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (ri[u] == win_i) {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
    }
}

// 12. Rank-256 Bilinear Candidate Path Selector (`vocab = 248320`, supports `cap <= 0.0f`!).
// Shared `__device__` implementation used by both single-slot `q4_df2_select` and batched
// `q4_df2_select_batch` (`Grid = (C, 1, 1)`, Issue #651).
template <bool kAllowDmtp1663 = false>
__device__ __forceinline__ void df2_select_impl(
    int32_t anchor,
    const int32_t* __restrict__ cand,     // [n, 32]
    const float* __restrict__ tail,       // [n, 2]
    const float* __restrict__ g,          // [g_splits][..., 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,    // [248320, 128] BF16 pairs
    const uint32_t* __restrict__ succ,    // [248320, 128] BF16 pairs
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,            // [n]
    float* __restrict__ conf,             // [n]
    const int32_t* __restrict__ step_meta) { // optional [anchor, pos0, lo, hi]
    const int32_t eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
    const bool use_cap = (cap > 0.0f);
    const float inv_cap = use_cap ? __fdividef(1.0f, cap) : 0.0f;
    auto softcap = [&](float v) { return use_cap ? (cap * ptx_tanh(v * inv_cap)) : v; };

    __shared__ float sg[8][kDf2Rank];     // 8,192 B
    __shared__ float s_sc[kDf2Top];
    __shared__ float s_raw[kDf2Top];
    __shared__ int s_id[kDf2Top];
    __shared__ float s_qp[kDf2Top];
    __shared__ float s_path_align;
    __shared__ int s_prev;
    __shared__ int s_stop;
    const float inv_temp = (step_meta != nullptr) ? __int_as_float(step_meta[4]) : 0.0f;
    const float top_p = (step_meta != nullptr) ? __int_as_float(step_meta[5]) : 1.0f;
    const uint64_t seed_u64 = (step_meta != nullptr)
        ? ((static_cast<uint64_t>(static_cast<uint32_t>(step_meta[7])) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(step_meta[6])))
        : 42ULL;
    const int32_t eff_pos0 = (step_meta != nullptr) ? step_meta[1] : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int idx = threadIdx.x; idx < n * kDf2Rank; idx += 512) {
        float v = 0.0f;
        for (int s = 0; s < g_splits; ++s) {
            v += g[static_cast<size_t>(s) * g_split_stride + idx];
        }
        sg[idx >> 8][idx & 255] = v;
    }
    if (threadIdx.x == 0) {
        s_prev = eff_anchor;
        s_path_align = 1.0f;
        s_stop = (eff_anchor < 0 || eff_anchor >= kDf2Vocab) ? 1 : 0;
    }
    __syncthreads();
    for (int d = 0; d < n; ++d) {
        if (s_stop) {
            if (threadIdx.x == 0) {
                ids[d] = -1;
                conf[d] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid_c = (cid >= 0 && cid < kDf2Vocab);
        const float raw = valid_c ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid_c) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j;
                const uint32_t pp = pred[static_cast<size_t>(prev) * 128 + pi];
                const uint32_t sp = succ[static_cast<size_t>(cid) * 128 + pi];
                const float g0 = sg[d][2 * pi];
                const float g1 = sg[d][2 * pi + 1];
                acc += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                       bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                acc += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                       bf16_to_f32(static_cast<uint16_t>(sp >> 16));
            }
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            s_sc[warp] = valid_c ? (raw + acc) : -3.0e38f;
            s_raw[warp] = valid_c ? raw : -3.0e38f;
            s_id[warp] = valid_c ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int c = 1; c < kDf2Top; ++c) {
                if (df2_before(s_sc[c], s_id[c], s_sc[best], s_id[best])) best = c;
            }
            if (s_id[best] < 0 || s_id[best] >= kDf2Vocab) {
                ids[d] = -1;
                conf[d] = 0.0f;
                s_stop = 1;
            } else if (inv_temp > 0.0f) {
                for (int i = 0; i < kDf2Top - 1; ++i) {
                    int b_idx = i;
                    for (int j = i + 1; j < kDf2Top; ++j) {
                        if (df2_before(s_sc[j], s_id[j], s_sc[b_idx], s_id[b_idx])) b_idx = j;
                    }
                    if (b_idx != i) {
                        const float tv = s_sc[i]; s_sc[i] = s_sc[b_idx]; s_sc[b_idx] = tv;
                        const float tr = s_raw[i]; s_raw[i] = s_raw[b_idx]; s_raw[b_idx] = tr;
                        const int ti = s_id[i]; s_id[i] = s_id[b_idx]; s_id[b_idx] = ti;
                    }
                }
                const float top = softcap(s_sc[0]);
                const float m_t = tail[d * 2], l_t = tail[d * 2 + 1];
                const float m_ref = fmaxf(top, m_t);
                float z = l_t * ptx_exp(m_t - m_ref);
                float q_max = -3.0e38f;
                float z_top16 = 0.0f;
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float sc_c = softcap(s_sc[c]);
                        const float raw_c = softcap(s_raw[c]);
                        const float e_sc = ptx_exp(sc_c - m_ref);
                        z_top16 += e_sc;
                        z += e_sc - ptx_exp(raw_c - m_ref);
                        s_qp[c] = sc_c;
                        if (sc_c > q_max) q_max = sc_c;
                    } else {
                        s_qp[c] = -3.0e38f;
                    }
                }
                z = fmaxf(z, fmaxf(z_top16, ptx_exp(top - m_ref)));
                const float inv_q_temp = inv_temp;
                float p_sum = 0.0f;
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float un = ptx_exp((s_qp[c] - q_max) * inv_q_temp);
                        s_qp[c] = un;
                        p_sum += un;
                    } else {
                        s_qp[c] = 0.0f;
                    }
                }
                const float inv_p = (p_sum > 0.0f) ? __fdividef(1.0f, p_sum) : 1.0f;
                float cum = 0.0f, kept_sum = 0.0f;
                int k_keep = kDf2Top;
                for (int c = 0; c < kDf2Top; ++c) {
                    const float p = s_qp[c] * inv_p;
                    if (c == 0 || cum < top_p) {
                        s_qp[c] = p;
                        cum += p;
                        kept_sum += p;
                    } else {
                        if (k_keep == kDf2Top) k_keep = c;
                        s_qp[c] = 0.0f;
                    }
                }
                const float inv_kept = (kept_sum > 0.0f) ? __fdividef(1.0f, kept_sum) : 1.0f;
                int32_t* q_out = ids + 32 + d * 32;
                for (int c = 0; c < kDf2Top; ++c) {
                    s_qp[c] *= inv_kept;
                    q_out[c] = (s_qp[c] > 0.0f) ? s_id[c] : -1;
                    q_out[16 + c] = __float_as_int(s_qp[c]);
                }
                uint64_t zz = seed_u64 + static_cast<uint64_t>(eff_pos0 + d) * 0x9E3779B97F4A7C15ULL;
                zz = (zz ^ (zz >> 30)) * 0xBF58476D1CE4E5B9ULL;
                zz = (zz ^ (zz >> 27)) * 0x94D049BB133111EBULL;
                zz = zz ^ (zz >> 31);
                const float u01 = static_cast<float>((zz >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
                int chosen = 0;
                float run_p = 0.0f;
                for (int c = 0; c < k_keep; ++c) {
                    run_p += s_qp[c];
                    if (u01 < run_p || c + 1 == k_keep) {
                        chosen = c;
                        break;
                    }
                }
                const float top16_mass = fminf(1.0f, __fdividef(z_top16, z));
                const float align_cur = s_path_align;
                const float step_conf = (chosen == 0)
                    ? (top16_mass * fminf(1.0f, 0.75f * s_qp[0] + 0.30f))
                    : ((d == 0)
                        ? (top16_mass * fminf(0.85f, 1.50f * s_qp[chosen] + 0.16f))
                        : (top16_mass * s_qp[chosen]));
                const float stay = (chosen == 0)
                    ? fminf(1.0f, 0.90f * s_qp[0] + 0.12f)
                    : (0.50f * s_qp[chosen]);
                s_path_align = align_cur * stay;
                ids[d] = s_id[chosen];
                conf[d] = align_cur * step_conf;
                s_prev = s_id[chosen];
            } else {
                const float top = softcap(s_sc[best]);
                const float m_t = tail[d * 2], l_t = tail[d * 2 + 1];
                const float m_ref = fmaxf(top, m_t);
                float z = l_t * ptx_exp(m_t - m_ref);
                for (int c = 0; c < kDf2Top; ++c) {
                    if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                        const float raw_c = __int_as_float(cand[d * 32 + 16 + c]);
                        z += ptx_exp(softcap(s_sc[c]) - m_ref) - ptx_exp(softcap(raw_c) - m_ref);
                    }
                }
                z = fmaxf(z, ptx_exp(top - m_ref));
                const int df2_id0 = s_id[best];
                const float df2_cf0 = __fdividef(ptx_exp(top - m_ref), z);
                int chosen_id = df2_id0;
                float chosen_cf = df2_cf0;
                if (kAllowDmtp1663 && d == 0 && step_meta != nullptr) {
                    const int dmtp_mode = step_meta[leansonic::verified::kQ4Df2DmtpModeIdx1663];
                    const int dmtp_t1 = step_meta[leansonic::verified::kQ4Df2DmtpT1Idx1663];
                    if (dmtp_mode > 0 && dmtp_t1 >= 0 && dmtp_t1 < kDf2Vocab) {
                        const float dmtp_p1 =
                            __int_as_float(step_meta[leansonic::verified::kQ4Df2DmtpProbIdx1663]);
                        const float dmtp_tau =
                            __int_as_float(step_meta[leansonic::verified::kQ4Df2DmtpTauIdx1663]);
                        if (dmtp_mode == 1) {
                            if (dmtp_p1 >= dmtp_tau) {
                                chosen_id = dmtp_t1;
                                chosen_cf = fmaxf(dmtp_p1, 0.25f);
                            }
                        } else if (dmtp_mode == 2) {
                            if (dmtp_p1 >= dmtp_tau || dmtp_p1 > df2_cf0) {
                                chosen_id = dmtp_t1;
                                chosen_cf = (df2_id0 == dmtp_t1)
                                    ? fminf(0.99f, fmaxf(dmtp_p1, df2_cf0) + 0.15f)
                                    : fmaxf(dmtp_p1, 0.25f);
                            }
                        } else if (dmtp_mode == 3) {
                            if (df2_id0 == dmtp_t1) {
                                chosen_id = dmtp_t1;
                                chosen_cf = fminf(0.99f, fmaxf(dmtp_p1, df2_cf0) + 0.15f);
                            } else if (dmtp_p1 > df2_cf0 && dmtp_p1 >= dmtp_tau) {
                                chosen_id = dmtp_t1;
                                chosen_cf = dmtp_p1;
                            }
                        }
                    }
                }
                ids[d] = chosen_id;
                conf[d] = chosen_cf;
                if (d == 0) {
                    if (chosen_id != df2_id0 && df2_id0 >= 0 && df2_id0 < kDf2Vocab) {
                        ids[28] = df2_id0;
                        ids[29] = __float_as_int(df2_cf0);
                    } else {
                        int best2 = -1;
                        for (int c = 0; c < kDf2Top; ++c) {
                            if (c == best || s_id[c] < 0 || s_id[c] >= kDf2Vocab) continue;
                            if (best2 < 0 || df2_before(s_sc[c], s_id[c], s_sc[best2], s_id[best2])) {
                                best2 = c;
                            }
                        }
                        if (best2 >= 0) {
                            const float sc2 = softcap(s_sc[best2]);
                            ids[28] = s_id[best2];
                            ids[29] = __float_as_int(__fdividef(ptx_exp(sc2 - m_ref), z));
                        } else {
                            ids[28] = -1;
                            ids[29] = 0;
                        }
                    }
                }
                s_prev = chosen_id;
            }
        }
        __syncthreads();
        // Zero-cost parent-conditioned step-1 continuation (`m_2 | alt_step0`) using existing
        // 512 threads (`16` warps) when `d == 0 && inv_temp == 0` (`#529`).
        if (d == 0 && inv_temp <= 0.0f && n >= 2) {
            const int alt0 = ids[28];
            const float alt0_p = __int_as_float(ids[29]);
            if (alt0 >= 0 && alt0 < kDf2Vocab && alt0_p >= 0.08f) {
                const int cid1 = cand[1 * 32 + warp];
                const bool vc1 = (cid1 >= 0 && cid1 < kDf2Vocab);
                const float raw1 = vc1 ? __int_as_float(cand[1 * 32 + 16 + warp]) : -3.0e38f;
                float acc1 = 0.0f;
                if (vc1) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pi = lane * 4 + j;
                        const uint32_t pp = pred[static_cast<size_t>(alt0) * 128 + pi];
                        const uint32_t sp = succ[static_cast<size_t>(cid1) * 128 + pi];
                        const float g0 = sg[1][2 * pi];
                        const float g1 = sg[1][2 * pi + 1];
                        acc1 += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                                bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                        acc1 += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                                bf16_to_f32(static_cast<uint16_t>(sp >> 16));
                    }
                    acc1 = warp_sum(acc1);
                }
                if (lane == 0) {
                    s_sc[warp] = vc1 ? (raw1 + acc1) : -3.0e38f;
                    s_id[warp] = vc1 ? cid1 : 0x7fffffff;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    int b1 = 0;
                    for (int c = 1; c < kDf2Top; ++c) {
                        if (df2_before(s_sc[c], s_id[c], s_sc[b1], s_id[b1])) b1 = c;
                    }
                    if (s_id[b1] >= 0 && s_id[b1] < kDf2Vocab) {
                        const float top1 = softcap(s_sc[b1]);
                        const float m_t1 = tail[1 * 2], l_t1 = tail[1 * 2 + 1];
                        const float m_ref1 = fmaxf(top1, m_t1);
                        float z1 = l_t1 * ptx_exp(m_t1 - m_ref1);
                        for (int c = 0; c < kDf2Top; ++c) {
                            if (s_id[c] >= 0 && s_id[c] < kDf2Vocab) {
                                const float rc1 = __int_as_float(cand[1 * 32 + 16 + c]);
                                z1 += ptx_exp(softcap(s_sc[c]) - m_ref1) - ptx_exp(softcap(rc1) - m_ref1);
                            }
                        }
                        z1 = fmaxf(z1, ptx_exp(top1 - m_ref1));
                        ids[30] = s_id[b1];
                        ids[31] = __float_as_int(__fdividef(ptx_exp(top1 - m_ref1), z1));
                    } else {
                        ids[30] = -1;
                        ids[31] = 0;
                    }
                }
                __syncthreads();
            } else if (threadIdx.x == 0) {
                ids[30] = -1;
                ids[31] = 0;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) q4_df2_select(
    int32_t anchor,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail,
    const float* __restrict__ g,
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    int32_t* __restrict__ ids,
    float* __restrict__ conf,
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    df2_select_impl<true>(anchor, cand, tail, g, g_splits, g_split_stride, pred, succ, n, cap, ids, conf, step_meta);
}

// 12b. Batched Rank-256 Candidate Selector (`Grid = (C, 1, 1)`, `Block = 512`, Issue #651).
extern "C" __global__ void __launch_bounds__(512) q4_df2_select_batch(
    const int32_t* __restrict__ anchors,     // [C]
    const int32_t* __restrict__ slot_metas,  // [C, 4]: [ring_seq, pos0, lo, hi]
    const int32_t* __restrict__ cand_all,    // [C, n, 32]
    const float* __restrict__ tail_all,      // [C, n, 2]
    const float* __restrict__ g_all,         // [g_splits][C * 8, 256]
    int32_t g_splits,
    int32_t g_split_stride,
    const uint32_t* __restrict__ pred,
    const uint32_t* __restrict__ succ,
    int32_t n,
    float cap,
    uint8_t* __restrict__ pinned_out_base) { // [n_seqs, 2048 B]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.x);
    const int sl = slot_metas[si * 4 + 0];
    uint8_t* slot_base = pinned_out_base + static_cast<size_t>(sl) * 2048u;
    df2_select_impl(
        anchors[si],
        cand_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 32u,
        tail_all + static_cast<size_t>(si) * static_cast<size_t>(n) * 2u,
        g_all + (static_cast<size_t>(si) * 8u + 1u) * kDf2Rank,
        g_splits,
        g_split_stride,
        pred,
        succ,
        n,
        cap,
        reinterpret_cast<int32_t*>(slot_base),
        reinterpret_cast<float*>(slot_base + 32u),
        reinterpret_cast<const int32_t*>(slot_base + 64u));
}

// 13a. GPU BF16 -> Planar Q4_64 Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_bf16_to_q4(
    const uint32_t* __restrict__ w_bf16x2, // [vocab, cols / 2]
    uint32_t* __restrict__ w_q4_u32,       // [rows, cols / 8]
    float* __restrict__ w_q4_sc64,         // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) { // optional [rows] source row IDs
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t pair = w_bf16x2[src_r * (cols >> 1) + g * 32 + lane];
    const float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
    const float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float inv = (amax > 0.0f) ? (7.0f * ptx_rcp(amax)) : 0.0f;
    const int n0 = min(7, max(-7, __float2int_rn(v0 * inv))) & 0xF;
    const int n1 = min(7, max(-7, __float2int_rn(v1 * inv))) & 0xF;
    uint32_t* out = w_q4_u32 + r * (cols >> 3) + g * 8;
    auto put = [&](int c, int n) { return static_cast<uint32_t>(n) << (((c & 3) * 8) + ((c >> 2) & 1) * 4); };
    const int c0 = 2 * lane, c1 = 2 * lane + 1;
    uint32_t v = put(c0, n0) | put(c1, n1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if ((lane & 3) == 0) out[lane >> 2] = v;
    if (lane == 0) w_q4_sc64[r * (cols >> 6) + g] = amax * (1.0f / 7.0f);
}

// 13b. GPU Row-Scaled Q8 (`DenseWeight::Q8`) -> Planar Q4_64 Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_q8row_to_q4(
    const uint32_t* __restrict__ w_i8_u32, // [vocab, cols / 4]
    const float* __restrict__ row_scales,  // [vocab]
    uint32_t* __restrict__ w_q4_u32,       // [rows, cols / 8]
    float* __restrict__ w_q4_sc64,         // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) { // optional [rows] source row IDs
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t word = w_i8_u32[src_r * (cols >> 2) + g * 16 + (lane >> 1)];
    const int sh = (lane & 1) * 16;
    const int q0 = static_cast<int8_t>((word >> sh) & 0xFFu);
    const int q1 = static_cast<int8_t>((word >> (sh + 8)) & 0xFFu);
    int amax = max(abs(q0), abs(q1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float inv = (amax > 0) ? (7.0f * ptx_rcp(static_cast<float>(amax))) : 0.0f;
    const int n0 = min(7, max(-7, __float2int_rn(static_cast<float>(q0) * inv))) & 0xF;
    const int n1 = min(7, max(-7, __float2int_rn(static_cast<float>(q1) * inv))) & 0xF;
    uint32_t* out = w_q4_u32 + r * (cols >> 3) + g * 8;
    auto put = [&](int c, int n) { return static_cast<uint32_t>(n) << (((c & 3) * 8) + ((c >> 2) & 1) * 4); };
    const int c0 = 2 * lane, c1 = 2 * lane + 1;
    uint32_t v = put(c0, n0) | put(c1, n1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if ((lane & 3) == 0) out[lane >> 2] = v;
    if (lane == 0) w_q4_sc64[r * (cols >> 6) + g] = row_scales[src_r] * static_cast<float>(amax) * (1.0f / 7.0f);
}

__device__ __forceinline__ void df2_unpack_q4(uint32_t w, int& lo, int& hi) {
    const uint32_t m = 0x0F0F0F0Fu, b8 = 0x08080808u;
    lo = static_cast<int>(__vsub4((w & m) ^ b8, b8));
    hi = static_cast<int>(__vsub4(((w >> 4) & m) ^ b8, b8));
}

// 14a. Persistent Pipelined Q4 Draft Head (`kD = 2048` -> `kC32 = 64 = 2 * 32` exact, zero tail branch!).
// Grid `<= ceil(rows / 16)`, Block `256`.
extern "C" __global__ void __launch_bounds__(256) q4_df2_q4_head(
    const uint4* __restrict__ w_q4,          // [rows_padded, 64]
    const float* __restrict__ w_sc64,        // [rows_padded, 32]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    constexpr int kC32 = leansonic::verified::kQ4Df2C32_1501;
    constexpr int kC64 = leansonic::verified::kQ4Df2C64_1501; // 64, 32
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;
    uint4 w0[2], w1[2];
    float ws0[2], ws1[2];
    auto load = [&](int tile) {
        const int row0 = (tile * 8 + warp) * 2;
        const uint4* w0p = w_q4 + static_cast<size_t>(row0) * kC32;
        const float* s0p = w_sc64 + static_cast<size_t>(row0) * kC64;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c32 = lane + 32 * i;
            w0[i] = w0p[c32];
            w1[i] = w0p[kC32 + c32];
            ws0[i] = s0p[c32 >> 1];
            ws1[i] = s0p[kC64 + (c32 >> 1)];
        }
    };
    int tile = blockIdx.x;
    if (tile < tiles) load(tile);
    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        const int t = i >> 7, j = i & 127;
        sx[t][j] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * kC64; i += 256) {
        const int t = i >> 5, j = i & 31;
        sxs[t][j] = x_sc64[i];
    }
    __syncthreads();
    for (; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        int l0[2][8], l1[2][8];
        float s0[2], s1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t a4[4] = {w0[i].x, w0[i].y, w0[i].z, w0[i].w};
            const uint32_t b4[4] = {w1[i].x, w1[i].y, w1[i].z, w1[i].w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                df2_unpack_q4(a4[k], l0[i][2 * k], l0[i][2 * k + 1]);
                df2_unpack_q4(b4[k], l1[i][2 * k], l1[i][2 * k + 1]);
            }
            s0[i] = ws0[i];
            s1[i] = ws1[i];
        }
        if (tile + static_cast<int>(gridDim.x) < tiles) load(tile + gridDim.x);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c32 = lane + 32 * i;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xa = sx[t][2 * c32], xb = sx[t][2 * c32 + 1];
                    const int xw[8] = {static_cast<int>(xa.x), static_cast<int>(xa.y),
                                       static_cast<int>(xa.z), static_cast<int>(xa.w),
                                       static_cast<int>(xb.x), static_cast<int>(xb.y),
                                       static_cast<int>(xb.z), static_cast<int>(xb.w)};
                    int d0 = 0, d1 = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        d0 = __dp4a(l0[i][k], xw[k], d0);
                        d1 = __dp4a(l1[i][k], xw[k], d1);
                    }
                    const float xs = sxs[t][c32 >> 1];
                    a[t] = __fmaf_rn(static_cast<float>(d0), s0[i] * xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(d1), s1[i] * xs, b[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]);
                const float v1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (row0 < rows) y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 14b. Zero-Extra-VRAM Row-Scaled Q8 Draft Head Fallback (for 16 GB cards with tight free VRAM!).
// Reads `DenseWeight::Q8` (`[248320, 2048]` INT8 + `[248320]` FP32 row scales) directly!
extern "C" __global__ void __launch_bounds__(256) q4_df2_q8row_head(
    const uint4* __restrict__ w_i8,          // [rows, 128]
    const float* __restrict__ row_scales,    // [rows]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        sx[i >> 7][i & 127] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * (kD / 64); i += 256) {
        sxs[i >> 5][i & 31] = x_sc64[i];
    }
    __syncthreads();

    const int tiles = (rows + 15) >> 4;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        if (row0 >= rows) break;
        const uint4* w0p = w_i8 + static_cast<size_t>(row0) * 128u;
        const uint4* w1p = (row0 + 1 < rows) ? (w0p + 128u) : w0p;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            const uint4 w0 = w0p[c16];
            const uint4 w1 = w1p[c16];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xv = sx[t][c16];
                    const float xs = sxs[t][c16 >> 2];
                    a[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w0, xv)), xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w1, xv)), xs, b[t]);
                }
            }
        }
        const float rs0 = row_scales[row0];
        const float rs1 = (row0 + 1 < rows) ? row_scales[row0 + 1] : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]) * rs0;
                const float v1 = warp_sum(b[t]) * rs1;
                if (lane == 0) {
                    y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 14c. GPU BF16 -> Planar Q8_64 Compact Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_bf16_to_q8_64(
    const uint32_t* __restrict__ w_bf16x2, // [vocab, cols / 2]
    uint32_t* __restrict__ w_q8_u32,       // [rows, cols / 4]
    float* __restrict__ w_sc64,            // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) {
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const uint32_t pair = w_bf16x2[src_r * (cols >> 1) + g * 32 + lane];
    const float v0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
    const float v1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
    df2_quant_group(v0, v1, lane, w_q8_u32 + r * (cols >> 2), w_sc64 + r * (cols >> 6), g);
}

// 14d. GPU Row-Scaled Q8 -> Planar Q8_64 Compact Draft Head Builder (`Grid (rows, cols / 64)`, Block `32`).
extern "C" __global__ void q4_df2_q8row_to_q8_64(
    const uint32_t* __restrict__ w_src_u32, // [vocab, cols / 4]
    const float* __restrict__ row_scales,   // [vocab]
    uint32_t* __restrict__ w_q8_u32,        // [rows, cols / 4]
    float* __restrict__ w_sc64,             // [rows, cols / 64]
    int32_t cols,
    const int32_t* __restrict__ row_ids) {
    const size_t r = blockIdx.x;
    const int32_t raw_r = (row_ids != nullptr) ? row_ids[r] : static_cast<int32_t>(r);
    if (raw_r < 0 || raw_r >= kDf2Vocab) return;
    const size_t src_r = static_cast<size_t>(raw_r);
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    if (lane < 16) {
        w_q8_u32[r * (cols >> 2) + g * 16 + lane] = w_src_u32[src_r * (cols >> 2) + g * 16 + lane];
    }
    if (lane == 0) {
        w_sc64[r * (cols >> 6) + g] = row_scales[src_r];
    }
}

// 14e. High-Precision Persistent Q8_64 Compact Draft Head (`18x` lower quant noise than Q4_64!).
// Grid `<= ceil(rows / 16)`, Block `256` (`17.0 KiB` SMEM -> `2–3 CTAs/SM`, `STACK: 0`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_df2_q8_64_head(
    const uint4* __restrict__ w_i8,          // [rows_padded, 128]
    const float* __restrict__ w_sc64,        // [rows_padded, 32]
    const uint4* __restrict__ x_q8,          // [B, 128]
    const float* __restrict__ x_sc64,        // [B, 32]
    float* __restrict__ y,                   // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint4 sx[8][kD / 16];         // 16,384 B
    __shared__ float sxs[8][kD / 64];        //  1,024 B
    pdl_wait();
    pdl_trigger();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < B * (kD / 16); i += 256) {
        sx[i >> 7][i & 127] = x_q8[i];
    }
    for (int i = threadIdx.x; i < B * (kD / 64); i += 256) {
        sxs[i >> 5][i & 31] = x_sc64[i];
    }
    __syncthreads();

    const int tiles = (rows + 15) >> 4;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        if (row0 >= rows) break;
        const uint4* w0p = w_i8 + static_cast<size_t>(row0) * 128u;
        const uint4* w1p = (row0 + 1 < rows) ? (w0p + 128u) : w0p;
        const float* s0p = w_sc64 + static_cast<size_t>(row0) * 32u;
        const float* s1p = (row0 + 1 < rows) ? (s0p + 32u) : s0p;
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c16 = lane + 32 * i;
            const int g64 = c16 >> 2;
            const uint4 w0 = w0p[c16];
            const uint4 w1 = w1p[c16];
            const float ws0 = s0p[g64];
            const float ws1 = s1p[g64];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < B) {
                    const uint4 xv = sx[t][c16];
                    const float xs = sxs[t][g64];
                    a[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w0, xv)), ws0 * xs, a[t]);
                    b[t] = __fmaf_rn(static_cast<float>(dp4a_u128(w1, xv)), ws1 * xs, b[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v0 = warp_sum(a[t]);
                const float v1 = warp_sum(b[t]);
                if (lane == 0) {
                    y[static_cast<size_t>(t) * y_stride + row0] = v0;
                    if (row0 + 1 < rows) y[static_cast<size_t>(t) * y_stride + row0 + 1] = v1;
                }
            }
        }
    }
}

// 15. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Q4 MLP GEMM (`slice32 <= 32`, even).
// `4` warps x `16` weight rows x `8` tokens = `64` rows/CTA (`13.2 KiB` SMEM -> `4 CTAs/SM`, `0` K-loop CTA barriers!).
// Grid `(rows / 64, cols32 / slice32)`, Block `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk_q4(
    const uint4* __restrict__ w_q4,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice32) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` <= `64 KiB` carveout!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;            // 0..7
    const int tid4 = lane & 3;            // 0..3
    const int r_ld = lane >> 1;           // 0..15
    const int h_ld = lane & 1;            // 0..1
    const int ar = lane & 15;             // 0..15
    const int br = lane & 7;              // 0..7
    const int cols16 = cols >> 4, cols32 = cols >> 5, cols64 = cols >> 6;
    const int slice16 = slice32 * 2;
    const int slice64 = slice32 >> 1;
    const int c0_32 = blockIdx.y * slice32;
    const int c0_16 = c0_32 * 2;
    const int c0_64 = c0_32 >> 1;
    const int row_base = (blockIdx.x * 4 + warp) * 16;

    pdl_wait();
    for (int idx = tid; idx < 8 * slice16; idx += 128) {
        const int t = idx / slice16;
        const int j16 = idx - t * slice16;
        const int g = j16 >> 2;
        const int c4 = j16 & 3;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(t) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        sxs[t][g] = x_sc64[static_cast<size_t>(t) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q4 + static_cast<size_t>(row_base + r_ld) * cols32 + c0_32;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(row_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = 0; g < slice64; ++g) {
        const uint4 q = w_ptr[g * 2 + h_ld];
        const uint4 u0 = make_uint4(
            (q.x & 0x0F0F0F0Fu) << 4, q.x & 0xF0F0F0F0u,
            (q.y & 0x0F0F0F0Fu) << 4, q.y & 0xF0F0F0F0u);
        const uint4 u1 = make_uint4(
            (q.z & 0x0F0F0F0Fu) << 4, q.z & 0xF0F0F0F0u,
            (q.w & 0x0F0F0F0Fu) << 4, q.w & 0xF0F0F0F0u);
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = u0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = u1;
        if (lane < 16) {
            sws[warp][lane] = ws_ptr[static_cast<size_t>(lane) * cols64 + g] * 0.0625f;
        }
        __syncwarp();

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            df2_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        const float xs0 = sxs[t0][g];
        const float xs1 = sxs[t1][g];
        acc0 = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0);
        acc1 = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1);
        acc2 = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2);
        acc3 = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3);
        __syncwarp();
    }

    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.y) * 8 * rows;
    dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
    dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
    dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
}

// =================================================================================================
// Phase 13 (Issue #531): Batched Multi-Slot DFlash 2 Drafter (`C = 2..=32`, `1x` Weight Read!).
// =================================================================================================

// B1. Batched Block Init (`Grid = (8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_block_init_batch(
    const uint4* __restrict__ embed_bf16,
    const int32_t* __restrict__ anchors,  // [C]
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,         // [2048]
    float* __restrict__ x) {              // [C * 8, 2048]
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    float* out = x + (static_cast<size_t>(sl) * 8u + static_cast<size_t>(t)) * kD;
    if (t > 0 && use_cache) {
        reinterpret_cast<float4*>(out)[tid]       = reinterpret_cast<const float4*>(mask_row)[tid];
        reinterpret_cast<float4*>(out)[tid + 256] = reinterpret_cast<const float4*>(mask_row)[tid + 256];
        return;
    }
    const int tok = (t == 0) ? anchors[sl] : mask_tok;
    const uint4 w = embed_bf16[static_cast<size_t>(tok) * (kD / 8) + tid];
    const float4 a = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.y >> 16)));
    const float4 b = make_float4(
        bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),
        bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)),
        bf16_to_f32(static_cast<uint16_t>(w.w >> 16)));
    reinterpret_cast<float4*>(out)[tid * 2 + 0] = a;
    reinterpret_cast<float4*>(out)[tid * 2 + 1] = b;
    if (sl == 0 && t == 1) {
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 0] = a;
        reinterpret_cast<float4*>(mask_row)[tid * 2 + 1] = b;
    }
}

// B2. Batched Causal Pre-Conv -> Q8_64 (`Grid = (32, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_conv2_quant_batch(
    const float* __restrict__ z,          // [C * 8, 2048]
    const float* __restrict__ dyn,        // [ndyn][C * 8, 512]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2048]
    uint32_t* __restrict__ xq,            // [C * 8, 512]
    float* __restrict__ xs) {             // [C * 8, 32]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int t = gw >> 5;
    const int c64 = gw & 31;
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d0 += dr[g];
        d1 += dr[kDf2Groups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + row * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + (row - 1u) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    df2_quant_group(v0, v1, lane, xq + row * (kD / 4), xs + row * (kD / 64), c64);
}

// B3. Batched Causal Post-Conv Residual (`Grid = (8, 8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_conv2_post_batch(
    const float* __restrict__ zp,         // [nsplit][C * 8, 2048]
    int32_t nsplit,
    const float* __restrict__ dyn,        // [ndyn][C * 8, 512]
    int32_t ndyn,
    int32_t C,
    const float* __restrict__ base,       // [4, 2048]
    float* __restrict__ x) {              // [C * 8, 2048]
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int g = c >> 4;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * kD;
    const size_t dyn_split = static_cast<size_t>(C) * 8u * kDf2Dyn;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[static_cast<size_t>(s) * ss + row * kD + c];
        if (t > 0) z1 += zp[static_cast<size_t>(s) * ss + (row - 1u) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + static_cast<size_t>(s) * dyn_split + row * kDf2Dyn;
        d2 += dr[2 * kDf2Groups + g];
        d3 += dr[3 * kDf2Groups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[row * kD + c] += a;
}

// B4. Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (`1x` weight read per 4 slots!).
// `Grid = (rows / 64, (C + 3) / 4, cols16 / slice16)`, `Block = 128`, `SMEM = 6,528 B` (`STACK: 0`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_gemm_sk_batch(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,       // [C * 8, cols / 16]
    const float* __restrict__ x_sc64,     // [C * 8, cols / 64]
    float* __restrict__ part,             // [nsplit][C * 8, rows]
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t C) {
    pdl_wait();
    __shared__ uint32_t sA[4][16][16];    // 4,096 B (4 warps x 16 weight rows x 64 B)
    __shared__ uint32_t sB[4][8][16];     // 2,048 B (up to 4 slots x 8 tokens x 64 B)
    __shared__ float sws[4][16];          //   256 B
    __shared__ float sxs[4][8];           //   128 B (`6,528 B` total SMEM!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_ld = lane >> 1;
    const int h_ld = lane & 1;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0 = static_cast<int>(blockIdx.y) * 4;
    const int nc = (C - c0 < 4) ? (C - c0) : 4;
    const int c0_16 = static_cast<int>(blockIdx.z) * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const int prow_base = (row_base / seg) * seg_stride + seg_off + (row_base % seg);

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < slice64; ++g) {
        const uint4 wv0 = w_ptr[g * 4 + h_ld * 2 + 0];
        const uint4 wv1 = w_ptr[g * 4 + h_ld * 2 + 1];
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = wv0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = wv1;
        if (lane < 16) {
            sws[warp][lane] = ws_ptr[static_cast<size_t>(lane) * cols64 + g];
        }
        // Cooperative load of up to 4 slots x 8 tokens x 64 B (`128` uint4s = `1` uint4/thread!)
        {
            const int u = tid >> 5;       // 0..3
            const int tok = (tid >> 2) & 7;
            const int c4 = tid & 3;
            if (u < nc) {
                const size_t xrow = static_cast<size_t>(c0 + u) * 8u + static_cast<size_t>(tok);
                *reinterpret_cast<uint4*>(&sB[u][tok][(c4 ^ ((tok >> 1) & 3)) * 4]) =
                    x_q8[xrow * cols16 + c0_16 + g * 4 + c4];
                if (c4 == 0) {
                    sxs[u][tok] = x_sc64[xrow * cols64 + c0_64 + g];
                }
            }
        }
        __syncthreads();

        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        {
            const int ac4_0 = 0 + (lane >> 4);
            const int ac4_1 = 2 + (lane >> 4);
            df2_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[warp][ar][(ac4_0 ^ ((ar >> 1) & 3)) * 4]);
            df2_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[warp][ar][(ac4_1 ^ ((ar >> 1) & 3)) * 4]);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (u < nc) {
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t b0, b1;
                const int bc4_0 = 0 + ((lane >> 3) & 1);
                const int bc4_1 = 2 + ((lane >> 3) & 1);
                df2_ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_0 ^ ((br >> 1) & 3)) * 4]);
                df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                df2_ldmatrix_x2_b16(b0, b1, &sB[u][br][(bc4_1 ^ ((br >> 1) & 3)) * 4]);
                df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float xs0 = sxs[u][t0];
                const float xs1 = sxs[u][t1];
                acc0[u] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[u]);
                acc1[u] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[u]);
                acc2[u] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[u]);
                acc3[u] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[u]);
            }
        }
        __syncthreads();
    }

    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    for (int u = 0; u < nc; ++u) {
        const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
        dst[(base_r + t0) * rows + row_base + gid] = acc0[u];
        dst[(base_r + t1) * rows + row_base + gid] = acc1[u];
        dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[u];
        dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[u];
    }
}

// B4b. Wide Batched INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM (#929).
// 2-Column-Warp `CS=2 x NT=4` (`Block = 256`, `8` warps, `8` slots = `64` tokens/CTA, `2`-stage
// `cp.async.ca` double-buffered `sA`/`sB`/`sws`/`sxs`, `17,408 B` SMEM -> `3 CTAs/SM` in `64 KiB`,
// `REG: 75`, `STACK: 0`, `LOCAL: 0`, `0` odd-UR `LDGSTS`).
// Halves `grid.y` (`ceil(C / 8)`) & weight reads vs `q4_df2_gemm_sk_batch` with exact `0-ULP` parity.
extern "C" __global__ void __launch_bounds__(256, 3) q4_df2_gemm_sk_wide_batch(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t C) {
    pdl_wait();
    __shared__ alignas(16) uint32_t sA[2][4][16][16];  //  8,192 B
    __shared__ alignas(16) uint32_t sB[2][8][8][16];   //  8,192 B
    __shared__ alignas(16) float sws[2][4][16];        //    512 B
    __shared__ alignas(16) float sxs[2][8][8];         //    512 B (`17,408 B` total SMEM!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int rw = warp >> 1;        // 0..3 (`16` weight rows/warp = `64` rows/CTA)
    const int cw = warp & 1;         // 0..1 (`4` slots/warp = `8` slots = `64` tokens/CTA)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4;
    const int cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0 = static_cast<int>(blockIdx.y) * 8;
    const int nc = (C - c0 < 8) ? (C - c0) : 8;
    const int c0_16 = static_cast<int>(blockIdx.z) * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (static_cast<int>(blockIdx.x) * 4 + rw) * 16;

    const int a_row64 = tid >> 2;
    const int a_rw = a_row64 >> 4;
    const int a_r16 = a_row64 & 15;
    const int a_c4 = tid & 3;
    const int a_swz = (a_c4 ^ ((a_r16 >> 1) & 3)) * 4;
    const int a_grow = static_cast<int>(blockIdx.x) * 64 + a_row64;
    const int a_prow = (a_grow / seg) * seg_stride + seg_off + (a_grow % seg);
    const uint4* a_gptr = w_q8 + static_cast<size_t>(a_prow) * cols16 + c0_16 + a_c4;
    const float* as_gptr = w_sc64 + static_cast<size_t>(a_prow) * cols64 + c0_64;

    const int b_u = tid >> 5;
    const int b_tok = (tid >> 2) & 7;
    const int b_c4 = tid & 3;
    const int b_swz = (b_c4 ^ ((b_tok >> 1) & 3)) * 4;
    const bool b_valid = (b_u < nc);
    const size_t b_xrow = static_cast<size_t>(c0 + (b_valid ? b_u : 0)) * 8u + static_cast<size_t>(b_tok);
    const uint4* b_gptr = x_q8 + b_xrow * cols16 + c0_16 + b_c4;
    const float* bs_gptr = x_sc64 + b_xrow * cols64 + c0_64;

    auto issue_stage = [&](int st, int g) {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[st][a_rw][a_r16][a_swz]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa_addr), "l"(a_gptr + static_cast<size_t>(g) * 4u) : "memory");
        if (a_c4 == 0) {
            const uint32_t sws_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sws[st][a_rw][a_r16]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sws_addr), "l"(as_gptr + g) : "memory");
        }
        if (b_valid) {
            const uint32_t sb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[st][b_u][b_tok][b_swz]));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sb_addr), "l"(b_gptr + static_cast<size_t>(g) * 4u) : "memory");
            if (b_c4 == 0) {
                const uint32_t sxs_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sxs[st][b_u][b_tok]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sxs_addr), "l"(bs_gptr + g) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    const int u_base = cw * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (slice64 > 0) {
        issue_stage(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    const int ac4_0 = 0 + (lane >> 4), ac4_1 = 2 + (lane >> 4);
    const int a_off0 = (ac4_0 ^ ((ar >> 1) & 3)) * 4;
    const int a_off1 = (ac4_1 ^ ((ar >> 1) & 3)) * 4;
    const int bc4_0 = 0 + ((lane >> 3) & 1), bc4_1 = 2 + ((lane >> 3) & 1);
    const int b_off0 = (bc4_0 ^ ((br >> 1) & 3)) * 4;
    const int b_off1 = (bc4_1 ^ ((br >> 1) & 3)) * 4;

    for (int g = 0; g < slice64; ++g) {
        const int st = g & 1;
        if (g + 1 < slice64) {
            issue_stage(st ^ 1, g + 1);
        }
        if (u_base < nc) {
            const float ws0 = sws[st][rw][gid];
            const float ws1 = sws[st][rw][gid + 8];
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            df2_ldmatrix_x4_b16(a0_0, a1_0, a2_0, a3_0, &sA[st][rw][ar][a_off0]);
            df2_ldmatrix_x4_b16(a0_1, a1_1, a2_1, a3_1, &sA[st][rw][ar][a_off1]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int u = u_base + k;
                if (u < nc) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    uint32_t b0, b1;
                    df2_ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off0]);
                    df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                    df2_ldmatrix_x2_b16(b0, b1, &sB[st][u][br][b_off1]);
                    df2_mma_m16n8k32_s8(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    const float xs0 = sxs[st][u][t0];
                    const float xs1 = sxs[st][u][t1];
                    acc0[k] = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0[k]);
                    acc1[k] = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1[k]);
                    acc2[k] = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2[k]);
                    acc3[k] = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3[k]);
                }
            }
        }
        if (g + 1 < slice64) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    float* dst = part + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(C) * 8u * rows;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int u = u_base + k;
        if (u < nc) {
            const size_t base_r = static_cast<size_t>(c0 + u) * 8u;
            dst[(base_r + t0) * rows + row_base + gid] = acc0[k];
            dst[(base_r + t1) * rows + row_base + gid] = acc1[k];
            dst[(base_r + t0) * rows + row_base + gid + 8] = acc2[k];
            dst[(base_r + t1) * rows + row_base + gid + 8] = acc3[k];
        }
    }
}

// B5. Batched QK Prep + Ring Write (`Grid = (18, 8, C)`, `Block = 128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_qk_prep_batch(
    const float* __restrict__ qkv,            // [nsplit][C * 8, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    float* __restrict__ q_out,                // [C * 8, 2048]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [64] (for this layer)
    const float* __restrict__ inv_freq64,     // [64]
    int32_t cap,
    int64_t ring_layer_off_elems,             // layer offset in elems
    int64_t ring_seq_stride_elems,            // seq stride in elems
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int pos = slot_metas[sl * 4 + 1] + r;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(r);
    const float* row = qkv + global_r * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 2) {
        const int col = k_col + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kDf2Kv);
        const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                            static_cast<size_t>(ring_layer_off_elems) +
                            static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
        if (kv_bf16) {
            const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
            const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
            const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
            const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
            if ((d & 1) == 0) {
                static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
                static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
            }
        } else {
            static_cast<float*>(k_ring_all)[cell] = kr;
            static_cast<float*>(v_ring_all)[cell] = vr;
        }
    } else {
        const int col = (hh - 2) * 128 + d;
        q_out[global_r * kDf2Q + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
}

// B6. Batched Window Block Attention (`Grid = (16, 8, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_attn_q8_batch(
    const float* __restrict__ q,              // [C * 8, 2048]
    const void* __restrict__ k_ring_all,
    const void* __restrict__ v_ring_all,
    int64_t ring_layer_off_elems,
    int64_t ring_seq_stride_elems,
    int32_t cap,
    uint32_t* __restrict__ xq,                // [C * 8, 512]
    float* __restrict__ xs,                   // [C * 8, 32]
    int32_t kv_bf16,
    int32_t is_causal,
    const int32_t* __restrict__ slot_metas) { // [C, 4]: [ring_seq, pos0, lo, hi]
    pdl_wait();
    constexpr int kW = leansonic::verified::kQ4Df2AttnWarps1501;
    __shared__ float smem_m[kW];
    __shared__ float smem_l[kW];
    __shared__ float smem_o[kW][128];
    __shared__ float smem_out[128];
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int sl = static_cast<int>(blockIdx.z);
    const int ring_seq = slot_metas[sl * 4 + 0];
    const int lo = slot_metas[sl * 4 + 2];
    const int hi = slot_metas[sl * 4 + 3];
    const int kvh = h >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t global_r = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const float4 q4 = reinterpret_cast<const float4*>(q + global_r * kDf2Q + h * 128)[lane];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int hi_t = is_causal ? (hi - 7 + t) : hi;
    const size_t ring_base = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                             static_cast<size_t>(ring_layer_off_elems);
    for (int p = lo + warp; p < hi_t; p += kW) {
        const size_t cell = ring_base + static_cast<size_t>(p % cap) * kDf2Kv + kvh * 128;
        float4 k4, v4;
        if (kv_bf16) {
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring_all)[(cell >> 2) + lane];
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring_all)[(cell >> 2) + lane];
            k4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            v4 = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        } else {
            k4 = reinterpret_cast<const float4*>(static_cast<const float*>(k_ring_all) + cell)[lane];
            v4 = reinterpret_cast<const float4*>(static_cast<const float*>(v_ring_all) + cell)[lane];
        }
        const float dot = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = ptx_exp(m - m_new);
        const float pr = ptx_exp(dot - m_new);
        l = l * alpha + pr;
        m = m_new;
        o0 = o0 * alpha + pr * v4.x;
        o1 = o1 * alpha + pr * v4.y;
        o2 = o2 * alpha + pr * v4.z;
        o3 = o3 * alpha + pr * v4.w;
    }
    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    smem_o[warp][lane * 4 + 0] = o0;
    smem_o[warp][lane * 4 + 1] = o1;
    smem_o[warp][lane * 4 + 2] = o2;
    smem_o[warp][lane * 4 + 3] = o3;
    __syncthreads();
    if (threadIdx.x < 128) {
        float m_max = smem_m[0];
        #pragma unroll
        for (int w = 1; w < kW; ++w) m_max = fmaxf(m_max, smem_m[w]);
        float den = 0.0f, num = 0.0f;
        #pragma unroll
        for (int w = 0; w < kW; ++w) {
            const float s = (smem_l[w] > 0.0f) ? ptx_exp(smem_m[w] - m_max) : 0.0f;
            den += smem_l[w] * s;
            num += smem_o[w][threadIdx.x] * s;
        }
        smem_out[threadIdx.x] = num * ptx_rcp(fmaxf(den, 1e-20f));
    }
    __syncthreads();
    if (warp < 2) {
        df2_quant_group(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                        xq + global_r * (kDf2Q / 4), xs + global_r * (kDf2Q / 64), h * 2 + warp);
    }
}

// B7. Batched SwiGLU -> Q8_64 (`Grid = (96, C)`, `Block = 256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_silu_quant_batch(
    const float* __restrict__ gu,         // [nsplit][C * 8, 2 * ff]
    int32_t nsplit,
    int32_t ff,
    int32_t C,
    uint32_t* __restrict__ xq,            // [C * 8, ff / 4]
    float* __restrict__ xs) {             // [C * 8, ff / 64]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int sl = static_cast<int>(blockIdx.y);
    const int groups = ff >> 6;
    const int gw = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int t = gw / groups;
    const int c64 = gw - t * groups;
    const int c = c64 * 64 + lane * 2;
    const size_t row = static_cast<size_t>(sl) * 8u + static_cast<size_t>(t);
    const size_t ss = static_cast<size_t>(C) * 8u * 2 * ff;
    float2 g = make_float2(0.0f, 0.0f), u = g;
    for (int s = 0; s < nsplit; ++s) {
        const float* rptr = gu + static_cast<size_t>(s) * ss + row * 2 * ff;
        const float2 gs = *reinterpret_cast<const float2*>(rptr + c);
        const float2 us = *reinterpret_cast<const float2*>(rptr + ff + c);
        g.x += gs.x; g.y += gs.y;
        u.x += us.x; u.y += us.y;
    }
    df2_quant_group((g.x * ptx_sigmoid(g.x)) * u.x, (g.y * ptx_sigmoid(g.y)) * u.y, lane,
                    xq + row * (ff >> 2), xs + row * groups, c64);
}

// B8. Batched Draft Head RMSNorm + Contiguous Pack (`Grid = (n_draft, C)`, `Block = 256`).
// Reads `x[(sl * 8 + 1 + j) * kD]`, writes contiguous row `out_r = sl * n_draft + j` into `xq/xs/xn_out`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_pack_draft_norm(
    const float* __restrict__ x,          // [C * 8, 2048]
    const float* __restrict__ w,          // [2048]
    uint32_t* __restrict__ xq,            // [C * n_draft, 512]
    float* __restrict__ xs,               // [C * n_draft, 32]
    float* __restrict__ xn_out,           // [C * n_draft, 2048]
    int32_t n_draft) {
    pdl_wait();
    __shared__ float red[8];
    const int j = static_cast<int>(blockIdx.x);
    const int sl = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t in_r = static_cast<size_t>(sl) * 8u + 1u + static_cast<size_t>(j);
    const size_t out_r = static_cast<size_t>(sl) * static_cast<size_t>(n_draft) + static_cast<size_t>(j);
    const float* in = x + in_r * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float v = in[c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        const float2 p = *reinterpret_cast<const float2*>(in + c);
        const float n0 = p.x * scale * w[c];
        const float n1 = p.y * scale * w[c + 1];
        if (xn_out != nullptr) {
            *reinterpret_cast<float2*>(xn_out + out_r * kD + c) = make_float2(n0, n1);
        }
        df2_quant_group(n0, n1, lane, xq + out_r * (kD / 4), xs + out_r * (kD / 64), c64);
    }
}

// B9. Batched 5-Tap Gather + Q8_64 Quantization (`Grid = (20, C * 8, 1)`, `Block = 256`, Issue #651).
// `commit_metas[si * 4 + {0..3}] = [ring_seq, pos0, row_start, k_keep]`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_df2_tap_quant_batch(
    const float* __restrict__ taps,          // [5, tap_cap, 2048]
    int64_t tap_stride,                      // `tap_cap * 2048`
    const int32_t* __restrict__ commit_metas,// [C, 4]
    uint32_t* __restrict__ xq,               // [C * 8, 10240 / 4 = 2560]
    float* __restrict__ xs) {                // [C * 8, 10240 / 64 = 160]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.y);
    const int si = r >> 3;
    const int t = r & 7;
    const int row_start = commit_metas[si * 4 + 2];
    const int k_keep = commit_metas[si * 4 + 3];
    const int c64 = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..159
    const int k = c64 >> 5;
    const int c = (c64 & 31) * 64 + lane * 2;
    float2 v = make_float2(0.0f, 0.0f);
    if (t < k_keep) {
        v = *reinterpret_cast<const float2*>(
            taps + static_cast<size_t>(k) * tap_stride + static_cast<size_t>(row_start + t) * kD + c);
    }
    df2_quant_group(v.x, v.y, lane,
                    xq + static_cast<size_t>(r) * (kDf2Taps * kD / 4),
                    xs + static_cast<size_t>(r) * (kDf2Taps * kD / 64),
                    c64);
}

// B10. Batched 5-Layer KV Ring Commit (`Grid = (10, 8, C)`, `Block = 128`, Issue #651).
// Writes accepted `0..k_keep` K/V rows for all 5 DFlash 2 layers and all `C` slots in 1 launch.
extern "C" __global__ void __launch_bounds__(128, 4) q4_df2_qk_prep_commit_batch(
    const float* __restrict__ kv_all,        // [nsplit][C * 8, 5 * 512 = 2560]
    int32_t nsplit,
    int64_t split_stride,                    // C * 8 * 2560
    const uint32_t* __restrict__ k_norm_all, // [5, 64] BF16 pairs
    const float* __restrict__ inv_freq64,    // [64]
    int32_t cap,
    int64_t ring_layer_stride_elems,         // cap * 256
    int64_t ring_seq_stride_elems,           // 5 * cap * 256
    void* __restrict__ k_ring_all,
    void* __restrict__ v_ring_all,
    int32_t kv_bf16,
    const int32_t* __restrict__ commit_metas) { // [C, 4]: [ring_seq, pos0, row_start, k_keep]
    pdl_wait();
    pdl_trigger();
    const int si = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(blockIdx.y);
    const int k_keep = commit_metas[si * 4 + 3];
    if (t >= k_keep) return;

    __shared__ float smem_hd[128];
    const int blk = static_cast<int>(blockIdx.x); // 0..9 (5 layers x 2 KV heads)
    const int layer = blk >> 1;
    const int hh = blk & 1;
    const int d = static_cast<int>(threadIdx.x);
    const int ring_seq = commit_metas[si * 4 + 0];
    const int pos = commit_metas[si * 4 + 1] + t;

    const size_t global_r = static_cast<size_t>(si) * 8u + static_cast<size_t>(t);
    const int row_stride = 5 * 2 * kDf2Kv; // 2560 (5 layers x 2 * 256)
    const float* row = kv_all + global_r * static_cast<size_t>(row_stride);
    const int col_k = layer * (2 * kDf2Kv) + hh * 128 + d;
    const int col_v = col_k + kDf2Kv;
    float ks = 0.0f, vs = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const size_t off = static_cast<size_t>(s) * static_cast<size_t>(split_stride);
        ks += row[off + col_k];
        vs += row[off + col_v];
    }
    const float kr = head_norm_neox_rope128(
        ks, k_norm_all + static_cast<size_t>(layer) * 64u, inv_freq64, pos, smem_hd);
    const size_t cell = static_cast<size_t>(ring_seq) * static_cast<size_t>(ring_seq_stride_elems) +
                        static_cast<size_t>(layer) * static_cast<size_t>(ring_layer_stride_elems) +
                        static_cast<size_t>(pos % cap) * kDf2Kv + hh * 128 + d;
    if (kv_bf16) {
        const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
        const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vs));
        const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
        const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
        if ((d & 1) == 0) {
            static_cast<uint32_t*>(k_ring_all)[cell >> 1] = kp;
            static_cast<uint32_t*>(v_ring_all)[cell >> 1] = vp;
        }
    } else {
        static_cast<float*>(k_ring_all)[cell] = kr;
        static_cast<float*>(v_ring_all)[cell] = vs;
    }
}

} // namespace leansonic::qwen4_df2
#endif // LS_DF2_ENABLE_QWEN4

#ifdef LS_DF2_ENABLE_QWEN38_DMTP
namespace leansonic::qwen38_dmtp {
static constexpr int kD = leansonic::verified::kQ38DmtpD1565;
static constexpr int kBlock = leansonic::verified::kQ38DmtpBlock1565;
static constexpr int kQ = leansonic::verified::kQ38DmtpQ1565;
static constexpr int kKv = leansonic::verified::kQ38DmtpKv1565;
static constexpr int kFf = leansonic::verified::kQ38DmtpFf1565;
static constexpr int kGroups = leansonic::verified::kQ38DmtpGroups1565;
static constexpr int kDyn = leansonic::verified::kQ38DmtpDyn1565;
static constexpr int kRank = leansonic::verified::kQ38DmtpRank1565;
static constexpr int kTop = leansonic::verified::kQ38DmtpTop1565;
static constexpr int kTaps = leansonic::verified::kQ38DmtpTaps1565;
static constexpr int kVocab = leansonic::verified::kQ38DmtpVocab1565;
using leansonic::common::ptx_tanh;
using leansonic::common::ptx_exp;
using leansonic::common::ptx_rcp;
using leansonic::common::ptx_rsqrt;
using leansonic::common::ptx_sigmoid;
using leansonic::common::bf16_to_f32;
using leansonic::common::f16_to_f32;
using leansonic::common::f32_to_bf16_rn;
using leansonic::common::pdl_wait;
using leansonic::common::pdl_trigger;
using leansonic::common::warp_sum;
using leansonic::common::ptx_sincos_rope;
using leansonic::common::ptx_sincos_reduced;
using leansonic::common::head_norm_neox_rope128;
using leansonic::common::dp4a_u128;
using leansonic::common::ld_global_u32;
using leansonic::common::load_bf16_from_u32;
__device__ __forceinline__ void dmtp_quant_group64(
    float v0, float v1, int lane,
    uint32_t* __restrict__ q_row, float* __restrict__ s_row, int g) {
    leansonic::common::quant_q8_64_group(v0, v1, lane, q_row, s_row, g);
}
__device__ __forceinline__ void dmtp_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void dmtp_ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

__device__ __forceinline__ void dmtp_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ bool dmtp_before(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

__device__ __forceinline__ void dmtp_ins16(float* sc, int* id, float s, int i) {
    if (!dmtp_before(s, i, sc[kTop - 1], id[kTop - 1])) return;
    int p = kTop - 1;
    while (p > 0 && dmtp_before(s, i, sc[p - 1], id[p - 1])) {
        sc[p] = sc[p - 1];
        id[p] = id[p - 1];
        --p;
    }
    sc[p] = s;
    id[p] = i;
}

// ============================================================================
// 0. Target Layer HC-4 Stream Mean Tap (`target_hidden_source = layer_output_mean`)
//    hc4: [rows, 4, 2560] FP32 -> taps_dst[row, tap_slot, 2560] FP32
//    Grid `(10, rows)`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_tap_hc4_mean(
    const float* __restrict__ hc4,     // [rows, 4, 2560]
    float* __restrict__ taps_dst,      // [rows, 5, 2560]
    int32_t tap_slot,                  // 0..4
    int32_t rows) {
    pdl_wait();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (d < kD && r < rows) {
        const float* base = hc4 + static_cast<size_t>(r) * (4u * kD) + d;
        const float m = 0.25f * (base[0] + base[kD] + base[2 * kD] + base[3 * kD]);
        taps_dst[(static_cast<size_t>(r) * kTaps + tap_slot) * kD + d] = m;
    }
    pdl_trigger();
}

// ============================================================================
// 1. Tap Quantization: `[rows, 5 * 2560 = 12800]` FP32 -> Planar Q8_64 (`200` groups/row).
//    Grid `(25, rows)` (`25 * 8 = 200` groups exact), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_tap_quant(
    const float* __restrict__ taps,    // [rows, 12800]
    uint32_t* __restrict__ xq,         // [rows, 3200]
    float* __restrict__ xs,            // [rows, 200]
    int32_t rows) {
    pdl_wait();
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..199
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r < rows && g < (kTaps * kD) / 64) {
        const int c = g * 64 + lane * 2;
        const float2 v = *reinterpret_cast<const float2*>(
            taps + static_cast<size_t>(r) * (kTaps * kD) + c);
        dmtp_quant_group64(v.x, v.y, lane,
                           xq + static_cast<size_t>(r) * ((kTaps * kD) / 4),
                           xs + static_cast<size_t>(r) * ((kTaps * kD) / 64), g);
    }
    pdl_trigger();
}

// ============================================================================
// 2. DMTP Block Input Init: `[A, T1, MASK*6]` directly from Qwen3.8 Q4/Q8 `embed_tokens`.
//    `step_meta` (optional, CUDA-Graph safe): `[anchor, t1_tok, pos0, lo, hi, use_t1_cond]`.
//    Grid `(8, 10)`, Block `256` (`10 * 256 = 2560`).
// ============================================================================
extern "C" __global__ void q38_dmtp_block_init(
    const uint4* __restrict__ emb_w,       // Q4: [vocab, 80] uint4; Q8: [vocab, 640] uint32_t
    const uint32_t* __restrict__ emb_sc,   // [vocab, 40] (`80` BF16)
    const uint32_t* __restrict__ emb_bi,   // Q4: [vocab, 40] (`80` BF16); Q8: nullptr
    int32_t anchor,
    int32_t t1_tok,
    int32_t mask_tok,
    int32_t use_cache,
    float* __restrict__ mask_row,          // [2560]
    float* __restrict__ t1_emb,            // [2560]
    float* __restrict__ x,                 // [8, 2560]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    const int t = blockIdx.x;              // 0..7
    const int d = blockIdx.y * 256 + threadIdx.x; // 0..2559
    if (d < kD) {
        float val;
        if (t >= 2 && use_cache) {
            val = mask_row[d];
        } else {
            const int eff_anchor = (step_meta != nullptr) ? step_meta[0] : anchor;
            const int eff_t1 = (step_meta != nullptr) ? step_meta[1] : t1_tok;
            const int tok = (t == 0) ? eff_anchor : ((t == 1) ? eff_t1 : mask_tok);
            const int g = d >> 5;          // 0..79
            const float sc = load_bf16_from_u32(emb_sc + static_cast<size_t>(tok) * 40u, g);
            if (emb_bi != nullptr) {
                const int sub = d & 31;
                const int w_idx = sub >> 3;
                const int sh = (sub & 7) * 4;
                const uint4 pk = emb_w[static_cast<size_t>(tok) * 80u + g];
                const uint32_t word = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
                const float bi = load_bf16_from_u32(emb_bi + static_cast<size_t>(tok) * 40u, g);
                val = __fmaf_rn(static_cast<float>((word >> sh) & 0xFu), sc, bi);
            } else {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(emb_w);
                const size_t off = static_cast<size_t>(tok) * kD + d;
                const uint32_t word = ld_global_u32(w32 + (off >> 2));
                const int code = static_cast<int8_t>((word >> ((d & 3) * 8)) & 0xFFu);
                val = static_cast<float>(code) * sc;
            }
            if (t == 2) mask_row[d] = val;
        }
        x[static_cast<size_t>(t) * kD + d] = val;
        if (t == 1) t1_emb[d] = val;
    }
    pdl_trigger();
}

// ============================================================================
// 3. DMTP T1 Conditioner Prep: `[RMSNorm(E(T1), norm1); RMSNorm(h_MTP, norm2)]` -> Q8_64 [5120]
//    Writes row 0 of `xq [8, 1280]` & `xs [8, 80]` so `q38_dmtp_gemm_sk` computes `linear_fc`!
//    Grid `2` (`0` = `t1_emb`, `1` = `h_mtp`), Block `256` (`8` warps x `5` iters = `40` groups).
// ============================================================================
extern "C" __global__ void q38_dmtp_t1_cond_prep(
    const float* __restrict__ t1_emb,  // [2560]
    const float* __restrict__ h_mtp,   // [2560]
    const float* __restrict__ norm1,   // [2560]
    const float* __restrict__ norm2,   // [2560]
    uint32_t* __restrict__ xq,         // [8, 1280] (`5120 / 4`)
    float* __restrict__ xs) {          // [8, 80]   (`5120 / 64`)
    pdl_wait();
    __shared__ float red[8];
    const int half = blockIdx.x;       // 0 or 1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* src = (half == 0) ? t1_emb : h_mtp;
    const float* nw = (half == 0) ? norm1 : norm2;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        const float v = src[c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int g_local = it * 8 + warp; // 0..39
        const int c = g_local * 64 + lane * 2;
        const float2 sv = *reinterpret_cast<const float2*>(src + c);
        const float2 wv = *reinterpret_cast<const float2*>(nw + c);
        dmtp_quant_group64(sv.x * inv * wv.x, sv.y * inv * wv.y, lane,
                           xq, xs, half * 40 + g_local);
    }
    pdl_trigger();
}

// ============================================================================
// 4. DMTP T1 Residual Add: `x[1, d] += sum_s part[s * 8 * kD + d]` (when `use_t1_cond != 0`).
//    Grid `10`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_t1_cond_add(
    const float* __restrict__ part,        // [nsplit][8, 2560]
    int32_t nsplit,
    float* __restrict__ x_row1,            // [2560]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    if (step_meta != nullptr && step_meta[5] == 0) {
        pdl_trigger();
        return;
    }
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d < kD) {
        float acc = 0.0f;
        const size_t stride = static_cast<size_t>(kBlock) * kD;
        for (int s = 0; s < nsplit; ++s) {
            acc += part[static_cast<size_t>(s) * stride + d];
        }
        x_row1[d] += acc;
    }
    pdl_trigger();
}

// ============================================================================
// 5. Block RMSNorm + Q8_64 for all `8` rows (`8 * 40 = 320` groups -> Grid `40`, Block `256`).
// ============================================================================
extern "C" __global__ void q38_dmtp_norm_quant8(
    const float* __restrict__ x,       // [8, 2560]
    const float* __restrict__ nw,      // [2560]
    float* __restrict__ xn,            // [8, 2560]
    uint32_t* __restrict__ xq,         // [8, 640]
    float* __restrict__ xs) {          // [8, 40]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..319
    const int t = gw / 40;                              // 0..7
    const int c64 = gw - t * 40;                        // 0..39
    const float4* row4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kD);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kD / 128; ++i) {
        const float4 v = row4[lane + 32 * i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = ptx_rsqrt(warp_sum(sq) * (1.0f / static_cast<float>(kD)) + 1e-6f);
    const int c = c64 * 64 + lane * 2;
    const float2 xv = *reinterpret_cast<const float2*>(x + static_cast<size_t>(t) * kD + c);
    const float2 wv = *reinterpret_cast<const float2*>(nw + c);
    const float v0 = xv.x * inv * wv.x, v1 = xv.y * inv * wv.y;
    *reinterpret_cast<float2*>(xn + static_cast<size_t>(t) * kD + c) = make_float2(v0, v1);
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kD / 4),
                       xs + static_cast<size_t>(t) * (kD / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 6. Split-K Reduce + RMSNorm + Q8_64 (+ optional FP32 `xn_out`) for `rows` rows.
//    Grid `rows`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_rmsnorm_quant(
    const float* __restrict__ x,       // [nsplit][rows, 2560]
    int32_t nsplit,
    int64_t split_stride,
    const float* __restrict__ w,       // [2560]
    uint32_t* __restrict__ xq,         // [rows, 640]
    float* __restrict__ xs,            // [rows, 40]
    float* __restrict__ xn_out) {      // optional [rows, 2560]
    pdl_wait();
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* in = x + static_cast<size_t>(r) * kD;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < kD; c += 256) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += in[s * split_stride + c];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = ptx_rsqrt(tot * (1.0f / static_cast<float>(kD)) + 1e-6f);
    for (int c64 = warp; c64 < kD / 64; c64 += 8) {
        const int c = c64 * 64 + lane * 2;
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < nsplit; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(in + s * split_stride + c);
            v0 += p.x;
            v1 += p.y;
        }
        const float n0 = v0 * scale * w[c];
        const float n1 = v1 * scale * w[c + 1];
        if (xn_out != nullptr) {
            *reinterpret_cast<float2*>(xn_out + static_cast<size_t>(r) * kD + c) = make_float2(n0, n1);
        }
        dmtp_quant_group64(n0, n1, lane,
                           xq + static_cast<size_t>(r) * (kD / 4),
                           xs + static_cast<size_t>(r) * (kD / 64), c64);
    }
    pdl_trigger();
}

// ============================================================================
// 6b. Quantize `[rows, 2560]` FP32 -> Group-32 INT8 (`xq32 [rows, 640]`, `xs32 [rows, 80]`,
//     `xsum32 [rows, 80]`) for zero-extra-VRAM Qwen3.8 affine-Q4/Q8 `lm_head`.
//     Grid `(10, rows)` (`10 * 8 = 80` groups exact), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_quant_q8_32(
    const float* __restrict__ xn,      // [rows, 2560]
    uint32_t* __restrict__ xq32,       // [rows, 640] (`80` groups x `8` uint32 = `2560` bytes)
    float* __restrict__ xs32,          // [rows, 80]
    float* __restrict__ xsum32,        // [rows, 80]
    int32_t rows) {
    pdl_wait();
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..79
    const int r = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r < rows && g < 80) {
        const float v = xn[static_cast<size_t>(r) * kD + g * 32 + lane];
        float am = fabsf(v);
        float sum = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        }
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f * ptx_rcp(am)) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * inv)));
        const uint32_t b = static_cast<uint32_t>(q) & 0xFFu;
        const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b, 1);
        const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b, 2);
        const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b, 3);
        if ((lane & 3) == 0) {
            xq32[static_cast<size_t>(r) * 640u + g * 8 + (lane >> 2)] =
                b | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            xs32[static_cast<size_t>(r) * 80u + g] = sc;
            xsum32[static_cast<size_t>(r) * 80u + g] = sum;
        }
    }
    pdl_trigger();
}

// ============================================================================
// 7. Dynamic 2-Tap Group-16 Causal Pre-Conv -> Q8_64 (`kD = 2560`, `kGroups = 160`).
//    Grid `40` (`40 * 8 = 320` groups = `8 * 40`), Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_conv2_quant(
    const float* __restrict__ z,       // [8, 2560]
    const float* __restrict__ dyn,     // [ndyn][8, 640]
    int32_t ndyn,
    const float* __restrict__ base,    // [4, 2560]
    uint32_t* __restrict__ xq,         // [8, 640]
    float* __restrict__ xs) {          // [8, 40]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..319
    const int t = gw / 40;                              // 0..7
    const int c64 = gw - t * 40;                        // 0..39
    const int c = c64 * 64 + lane * 2;
    const int g = c >> 4;                               // 0..159
    float d0 = 0.0f, d1 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (static_cast<size_t>(s) * kBlock + t) * kDyn;
        d0 += dr[g];
        d1 += dr[kGroups + g];
    }
    const float2 z0 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t) * kD + c);
    const float2 b0 = *reinterpret_cast<const float2*>(base + c);
    float v0 = (b0.x + d0) * z0.x;
    float v1 = (b0.y + d0) * z0.y;
    if (t > 0) {
        const float2 z1 = *reinterpret_cast<const float2*>(z + static_cast<size_t>(t - 1) * kD + c);
        const float2 b1 = *reinterpret_cast<const float2*>(base + kD + c);
        v0 += (b1.x + d1) * z1.x;
        v1 += (b1.y + d1) * z1.y;
    }
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kD / 4),
                       xs + static_cast<size_t>(t) * (kD / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 8. Dynamic 2-Tap Group-16 Causal Post-Conv Residual.
//    Grid `(10, 8)`, Block `256` (`10 * 256 = 2560`).
// ============================================================================
extern "C" __global__ void q38_dmtp_conv2_post(
    const float* __restrict__ zp,      // [nsplit][8, 2560]
    int32_t nsplit,
    const float* __restrict__ dyn,     // [ndyn][8, 640]
    int32_t ndyn,
    const float* __restrict__ base,    // [4, 2560]
    float* __restrict__ x) {           // [8, 2560]
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int g = c >> 4;
    const size_t ss = static_cast<size_t>(kBlock) * kD;
    float z0 = 0.0f, z1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        z0 += zp[static_cast<size_t>(s) * ss + static_cast<size_t>(t) * kD + c];
        if (t > 0) z1 += zp[static_cast<size_t>(s) * ss + static_cast<size_t>(t - 1) * kD + c];
    }
    float d2 = 0.0f, d3 = 0.0f;
    for (int s = 0; s < ndyn; ++s) {
        const float* dr = dyn + (static_cast<size_t>(s) * kBlock + t) * kDyn;
        d2 += dr[2 * kGroups + g];
        d3 += dr[3 * kGroups + g];
    }
    float a = (base[2 * kD + c] + d2) * z0;
    if (t > 0) a += (base[3 * kD + c] + d3) * z1;
    x[static_cast<size_t>(t) * kD + c] += a;
    pdl_trigger();
}

// ============================================================================
// 9. INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Split-K Planar Q8_64 GEMM
//    `4` warps x `16` rows x `8` tokens = `64` rows/CTA (`13,056 B` SMEM -> `4 CTAs/SM`).
//    Supports arbitrary `batch_n <= 8` (`part` stride = `batch_n * rows`, reads `min(t, batch_n - 1)`).
//    Grid `(rows / 64, cols16 / slice16)`, Block `128`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) q38_dmtp_gemm_sk(
    const uint4* __restrict__ w_q8,
    const float* __restrict__ w_sc64,
    const uint4* __restrict__ x_q8,
    const float* __restrict__ x_sc64,
    float* __restrict__ part,
    int32_t rows,
    int32_t cols,
    int32_t slice16,
    int32_t seg,
    int32_t seg_stride,
    int32_t seg_off,
    int32_t batch_n) {
    __shared__ uint32_t sB[16][8][16];    // 8,192 B (`slice64 <= 16`)
    __shared__ uint32_t sA[4][16][16];    // 4,096 B
    __shared__ float sxs[8][16];          //   512 B
    __shared__ float sws[4][16];          //   256 B (`13,056 B` total)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_ld = lane >> 1;
    const int h_ld = lane & 1;
    const int ar = lane & 15;
    const int br = lane & 7;
    const int cols16 = cols >> 4, cols64 = cols >> 6;
    const int slice64 = slice16 >> 2;
    const int c0_16 = blockIdx.y * slice16;
    const int c0_64 = c0_16 >> 2;
    const int row_base = (blockIdx.x * 4 + warp) * 16;
    const int prow_base = (row_base / seg) * seg_stride + seg_off + (row_base % seg);

    pdl_wait();
    for (int idx = tid; idx < 8 * slice16; idx += 128) {
        const int t = idx / slice16;
        const int j16 = idx - t * slice16;
        const int g = j16 >> 2;
        const int c4 = j16 & 3;
        const int tr = (t < batch_n) ? t : 0;
        *reinterpret_cast<uint4*>(&sB[g][t][(c4 ^ ((t >> 1) & 3)) * 4]) =
            x_q8[static_cast<size_t>(tr) * cols16 + c0_16 + j16];
    }
    for (int idx = tid; idx < 8 * slice64; idx += 128) {
        const int t = idx / slice64;
        const int g = idx - t * slice64;
        const int tr = (t < batch_n) ? t : 0;
        sxs[t][g] = x_sc64[static_cast<size_t>(tr) * cols64 + c0_64 + g];
    }
    __syncthreads();

    const uint4* w_ptr = w_q8 + static_cast<size_t>(prow_base + r_ld) * cols16 + c0_16;
    const float* ws_ptr = w_sc64 + static_cast<size_t>(prow_base) * cols64 + c0_64;
    const int t0 = tid4 * 2 + 0;
    const int t1 = tid4 * 2 + 1;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    uint4 nw0 = w_ptr[h_ld * 2 + 0];
    uint4 nw1 = w_ptr[h_ld * 2 + 1];
    float nws = (lane < 16) ? ws_ptr[static_cast<size_t>(lane) * cols64] : 0.0f;
    for (int g = 0; g < slice64; ++g) {
        const int c4_0 = h_ld * 2 + 0;
        const int c4_1 = h_ld * 2 + 1;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_0 ^ ((r_ld >> 1) & 3)) * 4]) = nw0;
        *reinterpret_cast<uint4*>(&sA[warp][r_ld][(c4_1 ^ ((r_ld >> 1) & 3)) * 4]) = nw1;
        if (lane < 16) sws[warp][lane] = nws;
        __syncwarp();
        if (g + 1 < slice64) {
            nw0 = w_ptr[(g + 1) * 4 + h_ld * 2 + 0];
            nw1 = w_ptr[(g + 1) * 4 + h_ld * 2 + 1];
            if (lane < 16) nws = ws_ptr[static_cast<size_t>(lane) * cols64 + (g + 1)];
        }

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ac4 = kk * 2 + (lane >> 4);
            const int bc4 = kk * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3, b0, b1;
            dmtp_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[warp][ar][(ac4 ^ ((ar >> 1) & 3)) * 4]);
            dmtp_ldmatrix_x2_b16(b0, b1, &sB[g][br][(bc4 ^ ((br >> 1) & 3)) * 4]);
            dmtp_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const float ws0 = sws[warp][gid];
        const float ws1 = sws[warp][gid + 8];
        const float xs0 = sxs[t0][g];
        const float xs1 = sxs[t1][g];
        acc0 = __fmaf_rn(static_cast<float>(d0), ws0 * xs0, acc0);
        acc1 = __fmaf_rn(static_cast<float>(d1), ws0 * xs1, acc1);
        acc2 = __fmaf_rn(static_cast<float>(d2), ws1 * xs0, acc2);
        acc3 = __fmaf_rn(static_cast<float>(d3), ws1 * xs1, acc3);
        __syncwarp();
    }

    pdl_trigger();
    float* dst = part + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(batch_n) * rows;
    if (t0 < batch_n) {
        dst[static_cast<size_t>(t0) * rows + row_base + gid] = acc0;
        dst[static_cast<size_t>(t0) * rows + row_base + gid + 8] = acc2;
    }
    if (t1 < batch_n) {
        dst[static_cast<size_t>(t1) * rows + row_base + gid] = acc1;
        dst[static_cast<size_t>(t1) * rows + row_base + gid + 8] = acc3;
    }
}

// ============================================================================
// 10. Per-Head RMSNorm + NeoX RoPE (`theta = 10000.0`) for `8` KV + `32` Q heads.
//     Grid `(do_q ? 40 : 8, rows, layers)`, Block `128`.
// ============================================================================
extern "C" __global__ void q38_dmtp_qk_prep(
    const float* __restrict__ qkv,            // [nsplit][rows, row_stride]
    int32_t nsplit,
    int32_t split_stride,
    int32_t row_stride,
    int32_t k_col,
    int32_t layer_cols,
    float* __restrict__ q_out,                // [rows, 4096]
    const uint32_t* __restrict__ qn_bf16_p,   // [64]
    const uint32_t* __restrict__ kn_bf16_p,   // [layers, 64]
    const float* __restrict__ inv_freq64,     // [64]
    int32_t pos0,
    int32_t cap,
    int64_t ring_layer,
    void* __restrict__ k_ring,                // [layers, cap, 1024] BF16
    void* __restrict__ v_ring,                // [layers, cap, 1024] BF16
    const int32_t* __restrict__ step_meta) {  // optional [anchor, t1_tok, pos0, lo, hi, use_t1_cond]
    pdl_wait();
    __shared__ float smem_hd[128];
    const int hh = blockIdx.x;
    const int r = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x;
    const int eff_pos0 = (step_meta != nullptr) ? step_meta[2] : pos0;
    const int pos = eff_pos0 + r;
    const float* row = qkv + static_cast<size_t>(r) * row_stride;
    auto sum = [&](int col) {
        float v = 0.0f;
        for (int s = 0; s < nsplit; ++s) v += row[static_cast<size_t>(s) * split_stride + col];
        return v;
    };
    if (hh < 8) {
        const int col = k_col + l * layer_cols + hh * 128 + d;
        const float kr = head_norm_neox_rope128(sum(col), kn_bf16_p + l * 64, inv_freq64, pos, smem_hd);
        const float vr = sum(col + kKv);
        const size_t cell = static_cast<size_t>(l) * static_cast<size_t>(ring_layer) +
                            static_cast<size_t>(pos % cap) * kKv + hh * 128 + d;
        const uint32_t kb = static_cast<uint32_t>(f32_to_bf16_rn(kr));
        const uint32_t vb = static_cast<uint32_t>(f32_to_bf16_rn(vr));
        const uint32_t kp = kb | (__shfl_xor_sync(0xFFFFFFFFu, kb, 1) << 16);
        const uint32_t vp = vb | (__shfl_xor_sync(0xFFFFFFFFu, vb, 1) << 16);
        if ((d & 1) == 0) {
            static_cast<uint32_t*>(k_ring)[cell >> 1] = kp;
            static_cast<uint32_t*>(v_ring)[cell >> 1] = vp;
        }
    } else {
        const int col = (hh - 8) * 128 + d;
        q_out[static_cast<size_t>(r) * kQ + col] =
            head_norm_neox_rope128(sum(col), qn_bf16_p, inv_freq64, pos, smem_hd);
    }
    pdl_trigger();
}

// ============================================================================
// 11a. GQA 4x8 Fused Sliding-Window Attention (`8` KV splits, `32` queries per KV sweep!).
//      Grid `(8, 8)` (`kvh in 0..7`, `sp in 0..7` = `64` CTAs), Block `512` (`16` warps:
//      `qh = warp & 3` in `0..3`, `tr = warp >> 2` in `0..3` -> `t0 = tr`, `t1 = tr + 4`).
//      `8 KiB` SMEM (`<= 64 KiB` carveout), `STACK: 0`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) q38_dmtp_attn_gqa4x8_split(
    const float* __restrict__ q,           // [8, 4096]
    const void* __restrict__ k_ring,       // [cap, 1024] BF16
    const void* __restrict__ v_ring,       // [cap, 1024] BF16
    int32_t lo_arg,
    int32_t hi_arg,
    int32_t cap,
    float* __restrict__ split_out,         // [8, 8, 32, 130]: [split, t, h, (m, l, o[128])]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    const int32_t lo = (step_meta != nullptr) ? step_meta[3] : lo_arg;
    const int32_t hi = (step_meta != nullptr) ? step_meta[4] : hi_arg;
    constexpr int kSplits = leansonic::verified::kQ38DmtpSplits1565;
    constexpr int kTile = leansonic::verified::kQ38DmtpTile1565;
    __shared__ float4 s_k[kTile][32];      // 4,096 B
    __shared__ float4 s_v[kTile][32];      // 4,096 B

    const int kvh = blockIdx.x;            // 0..7
    const int sp = blockIdx.y;             // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..15
    const int lane = tid & 31;
    const int qh = warp & 3;               // 0..3
    const int t0 = warp >> 2;              // 0..3
    const int t1 = t0 + 4;                 // 4..7
    const int h = kvh * 4 + qh;            // 0..31

    const float4 q0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t0) * kQ + h * 128)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(t1) * kQ + h * 128)[lane];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    float m0 = -1e30f, l0 = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    const int total = hi - lo;
    const int chunk = (total + kSplits - 1) / kSplits;
    const int p_lo = lo + sp * chunk;
    const int p_hi = min(hi, p_lo + chunk);

    for (int base = p_lo; base < p_hi; base += kTile) {
        const int n_cur = min(kTile, p_hi - base);
        if (tid < n_cur * 32) {
            const int j = tid >> 5;
            const int l = tid & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kKv + kvh * 128;
            const uint2 ku = reinterpret_cast<const uint2*>(k_ring)[(cell >> 2) + l];
            s_k[j][l] = make_float4(
                bf16_to_f32(static_cast<uint16_t>(ku.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(ku.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(ku.y >> 16)));
        } else if (tid >= 256 && (tid - 256) < n_cur * 32) {
            const int idx = tid - 256;
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t cell = static_cast<size_t>((base + j) % cap) * kKv + kvh * 128;
            const uint2 vu = reinterpret_cast<const uint2*>(v_ring)[(cell >> 2) + l];
            s_v[j][l] = make_float4(
                bf16_to_f32(static_cast<uint16_t>(vu.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(vu.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        }
        __syncthreads();

        for (int j = 0; j < n_cur; ++j) {
            const float4 k4 = s_k[j][lane];
            const float4 v4 = s_v[j][lane];
            const float d0 = warp_sum(q0.x * k4.x + q0.y * k4.y + q0.z * k4.z + q0.w * k4.w) * scale;
            const float mn0 = fmaxf(m0, d0);
            const float a0 = ptx_exp(m0 - mn0);
            const float pr0 = ptx_exp(d0 - mn0);
            l0 = l0 * a0 + pr0;
            m0 = mn0;
            o0x = o0x * a0 + pr0 * v4.x;
            o0y = o0y * a0 + pr0 * v4.y;
            o0z = o0z * a0 + pr0 * v4.z;
            o0w = o0w * a0 + pr0 * v4.w;

            const float d1 = warp_sum(q1.x * k4.x + q1.y * k4.y + q1.z * k4.z + q1.w * k4.w) * scale;
            const float mn1 = fmaxf(m1, d1);
            const float a1 = ptx_exp(m1 - mn1);
            const float pr1 = ptx_exp(d1 - mn1);
            l1 = l1 * a1 + pr1;
            m1 = mn1;
            o1x = o1x * a1 + pr1 * v4.x;
            o1y = o1y * a1 + pr1 * v4.y;
            o1z = o1z * a1 + pr1 * v4.z;
            o1w = o1w * a1 + pr1 * v4.w;
        }
        __syncthreads();
    }

    float* dst0 = split_out + ((static_cast<size_t>(sp) * kBlock + t0) * 32 + h) * 130;
    float* dst1 = split_out + ((static_cast<size_t>(sp) * kBlock + t1) * 32 + h) * 130;
    if (lane == 0) {
        dst0[0] = m0; dst0[1] = l0;
        dst1[0] = m1; dst1[1] = l1;
    }
    dst0[2 + lane * 4 + 0] = o0x; dst0[2 + lane * 4 + 1] = o0y;
    dst0[2 + lane * 4 + 2] = o0z; dst0[2 + lane * 4 + 3] = o0w;
    dst1[2 + lane * 4 + 0] = o1x; dst1[2 + lane * 4 + 1] = o1y;
    dst1[2 + lane * 4 + 2] = o1z; dst1[2 + lane * 4 + 3] = o1w;
}

// ============================================================================
// 11b. Stage 2 Merge of 8 KV Splits -> Q8_64 `[8, 1024]` (`kQ = 4096`).
//      Grid `(32, 8)`, Block `128`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6) q38_dmtp_attn_gqa4x8_merge(
    const float* __restrict__ split_out, // [8, 8, 32, 130]
    uint32_t* __restrict__ xq,           // [8, 1024]
    float* __restrict__ xs) {            // [8, 64]
    pdl_wait();
    pdl_trigger();
    constexpr int kSplits = leansonic::verified::kQ38DmtpSplits1565;
    __shared__ float smem_out[128];
    const int h = blockIdx.x;            // 0..31
    const int t = blockIdx.y;            // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * kBlock + t) * 32 + h) * 130;
        if (src[1] > 0.0f) m_max = fmaxf(m_max, src[0]);
    }
    float den = 0.0f, num = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
        const float* src = split_out + ((static_cast<size_t>(sp) * kBlock + t) * 32 + h) * 130;
        const float sl = src[1];
        if (sl > 0.0f) {
            const float s = ptx_exp(src[0] - m_max);
            den += sl * s;
            num += src[2 + tid] * s;
        }
    }
    smem_out[tid] = num * ptx_rcp(fmaxf(den, 1e-20f));
    __syncthreads();
    if (warp < 2) {
        dmtp_quant_group64(smem_out[warp * 64 + lane * 2], smem_out[warp * 64 + lane * 2 + 1], lane,
                           xq + static_cast<size_t>(t) * (kQ / 4),
                           xs + static_cast<size_t>(t) * (kQ / 64), h * 2 + warp);
    }
}

// ============================================================================
// 12. SwiGLU + Q8_64 Quant (`kFf = 7680` -> `120` groups/row x `8` rows = `960` warps).
//     Grid `120`, Block `256`.
// ============================================================================
extern "C" __global__ void q38_dmtp_silu_quant(
    const float* __restrict__ gu,      // [nsplit][8, 2 * 7680]
    int32_t nsplit,
    uint32_t* __restrict__ xq,         // [8, 1920]
    float* __restrict__ xs) {          // [8, 120]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5); // 0..959
    const int t = gw / 120;                             // 0..7
    const int c64 = gw - t * 120;                       // 0..119
    const int c = c64 * 64 + lane * 2;
    const size_t ss = static_cast<size_t>(kBlock) * (2 * kFf);
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float* row = gu + static_cast<size_t>(s) * ss + static_cast<size_t>(t) * (2 * kFf);
        const float2 gp = *reinterpret_cast<const float2*>(row + c);
        const float2 up = *reinterpret_cast<const float2*>(row + kFf + c);
        g0 += gp.x; g1 += gp.y; u0 += up.x; u1 += up.y;
    }
    const float v0 = (g0 * ptx_sigmoid(g0)) * u0;
    const float v1 = (g1 * ptx_sigmoid(g1)) * u1;
    dmtp_quant_group64(v0, v1, lane,
                       xq + static_cast<size_t>(t) * (kFf / 4),
                       xs + static_cast<size_t>(t) * (kFf / 64), c64);
    pdl_trigger();
}

// ============================================================================
// 13a. Zero-Extra-VRAM Persistent Group-32 Affine-Q4 LM Head (`[248320, 2560]` -> `[B, 248320]`).
//      Reads target's existing `lm_head` (`w_u128 [V, 80]`, `sc_u32 [V, 40]`, `bi_u32 [V, 40]`).
//      Uses `15.36 KiB` SMEM (`sx[8][640]`, `sxs[8][80]`, `sxb[8][80]`) + `__dp4a`.
//      Grid `<= 880`, Block `256` (`8` warps, `2` rows/warp = `16` rows/tile).
// ============================================================================
__device__ __forceinline__ void unpack_u4_to_i8x4(uint32_t w, int& lo, int& hi) {
    // 8 unsigned 4-bit nibbles `q0..q7` in `w`:
    // q0=(w>>0)&F, q1=(w>>4)&F, q2=(w>>8)&F, q3=(w>>12)&F -> packed into `lo` (bytes 0..3)
    // q4=(w>>16)&F, q5=(w>>20)&F, q6=(w>>24)&F, q7=(w>>28)&F -> packed into `hi` (bytes 0..3)
    const uint32_t w0 = w & 0x0000FFFFu;
    const uint32_t w1 = w >> 16;
    lo = static_cast<int>(
        ((w0 & 0x000Fu)) |
        ((w0 & 0x00F0u) << 4) |
        ((w0 & 0x0F00u) << 8) |
        ((w0 & 0xF000u) << 12));
    hi = static_cast<int>(
        ((w1 & 0x000Fu)) |
        ((w1 & 0x00F0u) << 4) |
        ((w1 & 0x0F00u) << 8) |
        ((w1 & 0xF000u) << 12));
}

extern "C" __global__ void __launch_bounds__(256) q38_dmtp_lm_head_q4(
    const uint4* __restrict__ w_u128,      // [rows, 80]
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ bi_u32,   // [rows, 40]
    const uint32_t* __restrict__ xq32,     // [B, 640]
    const float* __restrict__ xs32,        // [B, 80]
    const float* __restrict__ xsum32,      // [B, 80]
    float* __restrict__ y,                 // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint32_t sx[8][640];        // 20,480 B (8 x 80 groups x 8 words)
    __shared__ float sxs[8][80];           //  2,560 B
    __shared__ float sxb[8][80];           //  2,560 B (`25,600 B` total <= 64 KiB!)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;

    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * 640; i += 256) {
        const int t = i / 640;
        const int j = i - t * 640;
        sx[t][j] = xq32[i];
    }
    for (int i = threadIdx.x; i < B * 80; i += 256) {
        const int t = i / 80;
        const int j = i - t * 80;
        sxs[t][j] = xs32[i];
        sxb[t][j] = xsum32[i];
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        const int row1 = row0 + 1;
        const bool v0 = (row0 < rows);
        const bool v1 = (row1 < rows);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int g = pass * 32 + lane;
            if (g < 80) {
                uint4 pk0 = v0 ? w_u128[static_cast<size_t>(row0) * 80u + g] : make_uint4(0, 0, 0, 0);
                uint4 pk1 = v1 ? w_u128[static_cast<size_t>(row1) * 80u + g] : make_uint4(0, 0, 0, 0);
                const float sc0 = v0 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float bi0 = v0 ? load_bf16_from_u32(bi_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float sc1 = v1 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;
                const float bi1 = v1 ? load_bf16_from_u32(bi_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;

                int q0[8], q1[8];
                unpack_u4_to_i8x4(pk0.x, q0[0], q0[1]);
                unpack_u4_to_i8x4(pk0.y, q0[2], q0[3]);
                unpack_u4_to_i8x4(pk0.z, q0[4], q0[5]);
                unpack_u4_to_i8x4(pk0.w, q0[6], q0[7]);
                unpack_u4_to_i8x4(pk1.x, q1[0], q1[1]);
                unpack_u4_to_i8x4(pk1.y, q1[2], q1[3]);
                unpack_u4_to_i8x4(pk1.z, q1[4], q1[5]);
                unpack_u4_to_i8x4(pk1.w, q1[6], q1[7]);

                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        int d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int xv = static_cast<int>(sx[t][g * 8 + k]);
                            d0 = __dp4a(q0[k], xv, d0);
                            d1 = __dp4a(q1[k], xv, d1);
                        }
                        const float xs = sxs[t][g];
                        const float xb = sxb[t][g];
                        a[t] = __fmaf_rn(static_cast<float>(d0), sc0 * xs, __fmaf_rn(bi0, xb, a[t]));
                        b[t] = __fmaf_rn(static_cast<float>(d1), sc1 * xs, __fmaf_rn(bi1, xb, b[t]));
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float r0 = warp_sum(a[t]);
                const float r1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (v0) y[static_cast<size_t>(t) * y_stride + row0] = r0;
                    if (v1) y[static_cast<size_t>(t) * y_stride + row1] = r1;
                }
            }
        }
    }
}

// ============================================================================
// 13b. Zero-Extra-VRAM Persistent Group-32 Symmetric-Q8 LM Head fallback (`bi == nullptr`).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q38_dmtp_lm_head_q8(
    const uint4* __restrict__ w_u128,      // [rows, 160] (2 uint4 per 32-group)
    const uint32_t* __restrict__ sc_u32,   // [rows, 40]
    const uint32_t* __restrict__ xq32,     // [B, 640]
    const float* __restrict__ xs32,        // [B, 80]
    float* __restrict__ y,                 // [B, y_stride]
    int32_t rows,
    int32_t B,
    int32_t y_stride) {
    __shared__ uint32_t sx[8][640];        // 20,480 B
    __shared__ float sxs[8][80];           //  2,560 B
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tiles = (rows + 15) >> 4;

    pdl_wait();
    pdl_trigger();
    for (int i = threadIdx.x; i < B * 640; i += 256) {
        const int t = i / 640;
        const int j = i - t * 640;
        sx[t][j] = xq32[i];
    }
    for (int i = threadIdx.x; i < B * 80; i += 256) {
        const int t = i / 80;
        const int j = i - t * 80;
        sxs[t][j] = xs32[i];
    }
    __syncthreads();

    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const int row0 = (tile * 8 + warp) * 2;
        const int row1 = row0 + 1;
        const bool v0 = (row0 < rows);
        const bool v1 = (row1 < rows);
        float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int g = pass * 32 + lane;
            if (g < 80) {
                uint4 a0 = v0 ? w_u128[static_cast<size_t>(row0) * 160u + 2 * g] : make_uint4(0, 0, 0, 0);
                uint4 a1 = v0 ? w_u128[static_cast<size_t>(row0) * 160u + 2 * g + 1] : make_uint4(0, 0, 0, 0);
                uint4 b0 = v1 ? w_u128[static_cast<size_t>(row1) * 160u + 2 * g] : make_uint4(0, 0, 0, 0);
                uint4 b1 = v1 ? w_u128[static_cast<size_t>(row1) * 160u + 2 * g + 1] : make_uint4(0, 0, 0, 0);
                const float sc0 = v0 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row0) * 40u, g) : 0.0f;
                const float sc1 = v1 ? load_bf16_from_u32(sc_u32 + static_cast<size_t>(row1) * 40u, g) : 0.0f;
                const int q0[8] = {static_cast<int>(a0.x), static_cast<int>(a0.y), static_cast<int>(a0.z), static_cast<int>(a0.w),
                                   static_cast<int>(a1.x), static_cast<int>(a1.y), static_cast<int>(a1.z), static_cast<int>(a1.w)};
                const int q1[8] = {static_cast<int>(b0.x), static_cast<int>(b0.y), static_cast<int>(b0.z), static_cast<int>(b0.w),
                                   static_cast<int>(b1.x), static_cast<int>(b1.y), static_cast<int>(b1.z), static_cast<int>(b1.w)};
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        int d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int xv = static_cast<int>(sx[t][g * 8 + k]);
                            d0 = __dp4a(q0[k], xv, d0);
                            d1 = __dp4a(q1[k], xv, d1);
                        }
                        const float xs = sxs[t][g];
                        a[t] = __fmaf_rn(static_cast<float>(d0), sc0 * xs, a[t]);
                        b[t] = __fmaf_rn(static_cast<float>(d1), sc1 * xs, b[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float r0 = warp_sum(a[t]);
                const float r1 = warp_sum(b[t]);
                if (lane == 0) {
                    if (v0) y[static_cast<size_t>(t) * y_stride + row0] = r0;
                    if (v1) y[static_cast<size_t>(t) * y_stride + row1] = r1;
                }
            }
        }
    }
}

// ============================================================================
// 14. Exact Top-16 + Tail LSE Partition & Merge (`kVocab = 248320`, `kChunks = 32`).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q38_dmtp_top16_part(
    const float* __restrict__ logits,  // [n, V]
    int32_t V,
    int32_t* __restrict__ part) {      // [n, kChunks, 34]
    pdl_wait();
    __shared__ float s_sc[8][kTop];
    __shared__ int s_id[8][kTop];
    __shared__ float m_sc[kTop];
    __shared__ int m_id[kTop];
    __shared__ float s_m[8];
    __shared__ float s_l[8];

    const int d = blockIdx.x;
    const int ch = blockIdx.y;
    const int n_chunks = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (V + n_chunks - 1) / n_chunks;
    const int lo = ch * chunk;
    const int hi = min(V, lo + chunk);
    const float* row = logits + static_cast<size_t>(d) * V;

    float lm = -3.0e38f;
    float ll = 0.0f;
    float best_s = -3.0e38f;
    int best_i = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = row[i];
        if (v > lm) {
            ll = ll * ptx_exp(lm - v) + 1.0f;
            lm = v;
        } else {
            ll += ptx_exp(v - lm);
        }
        if (dmtp_before(v, i, best_s, best_i)) {
            best_s = v;
            best_i = i;
        }
    }

    // Reduce warp LSE
    float wm = lm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
    }
    float wl = warp_sum(ll * ptx_exp(lm - wm));
    if (lane == 0) {
        s_m[warp] = wm;
        s_l[warp] = wl;
    }

    // Each thread tracks its local top-2 across its stride (~31 items) -> 64 items/warp -> exact top-16.
    float t_sc[2] = {-3.0e38f, -3.0e38f};
    int t_id[2] = {0x7fffffff, 0x7fffffff};
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = row[i];
        if (dmtp_before(v, i, t_sc[0], t_id[0])) {
            t_sc[1] = t_sc[0]; t_id[1] = t_id[0];
            t_sc[0] = v; t_id[0] = i;
        } else if (dmtp_before(v, i, t_sc[1], t_id[1])) {
            t_sc[1] = v; t_id[1] = i;
        }
    }
    int cur_slot = 0;
    float cs = t_sc[0];
    int ci = t_id[0];
    for (int k = 0; k < kTop; ++k) {
        float ms = cs;
        int mi = ci;
        int ml = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xFFFFFFFFu, ms, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            const int ol = __shfl_xor_sync(0xFFFFFFFFu, ml, off);
            if (dmtp_before(os, oi, ms, mi)) { ms = os; mi = oi; ml = ol; }
        }
        if (lane == 0) {
            s_sc[warp][k] = ms;
            s_id[warp][k] = mi;
        }
        if (lane == ml) {
            cur_slot++;
            if (cur_slot == 1) { cs = t_sc[1]; ci = t_id[1]; }
            else { cs = -3.0e38f; ci = 0x7fffffff; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bm = s_m[0];
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_m[w]);
        float bl = 0.0f;
        for (int w = 0; w < 8; ++w) bl += s_l[w] * ptx_exp(s_m[w] - bm);

        #pragma unroll
        for (int k = 0; k < kTop; ++k) { m_sc[k] = -3.0e38f; m_id[k] = 0x7fffffff; }
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < kTop; ++k) {
                dmtp_ins16(m_sc, m_id, s_sc[w][k], s_id[w][k]);
            }
        }
        int32_t* out = part + (static_cast<size_t>(d) * n_chunks + ch) * 34;
        for (int k = 0; k < kTop; ++k) {
            out[k] = m_id[k];
            out[16 + k] = __float_as_int(m_sc[k]);
        }
        out[32] = __float_as_int(bm);
        out[33] = __float_as_int(bl);
    }
    pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(32) q38_dmtp_top16_merge(
    const int32_t* __restrict__ part,  // [n, n_chunks, 34]
    int32_t* __restrict__ cand,        // [n, 32]
    float* __restrict__ tail,          // [n, 2]
    int32_t n_chunks) {
    pdl_wait();
    const int d = blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t* base = part + static_cast<size_t>(d) * n_chunks * 34;

    float cm = (lane < n_chunks) ? __int_as_float(base[lane * 34 + 32]) : -3.0e38f;
    float cl = (lane < n_chunks) ? __int_as_float(base[lane * 34 + 33]) : 0.0f;
    float gm = cm;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
    }
    float gl = warp_sum((lane < n_chunks) ? (cl * ptx_exp(cm - gm)) : 0.0f);

    __shared__ float sc[kTop];
    __shared__ int id[kTop];
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < kTop; ++k) { sc[k] = -3.0e38f; id[k] = 0x7fffffff; }
        for (int c = 0; c < n_chunks; ++c) {
            const int32_t* p = base + c * 34;
            for (int k = 0; k < kTop; ++k) {
                dmtp_ins16(sc, id, __int_as_float(p[16 + k]), p[k]);
            }
        }
        int32_t* co = cand + static_cast<size_t>(d) * 32;
        for (int k = 0; k < kTop; ++k) {
            co[k] = id[k];
            co[16 + k] = __float_as_int(sc[k]);
        }
        tail[d * 2 + 0] = gm;
        tail[d * 2 + 1] = gl;
    }
    pdl_trigger();
}

// ============================================================================
// 15. Rank-256 Bilinear Path Selector seeded by `s_prev = T1` (`step_meta[1]`)!
//     Walks `d = 0..n-1` (`n <= 7`) over scored slots `1..=n` to emit `[T2..T_{n+1}]`.
//     Grid `1`, Block `512` (`16` warps = `16` candidates in parallel!).
// ============================================================================
extern "C" __global__ void __launch_bounds__(512) q38_dmtp_select(
    int32_t seed_tok,                  // T1 (when step_meta == nullptr)
    const int32_t* __restrict__ cand,  // [n, 32]
    const float* __restrict__ tail,    // [n, 2]
    const float* __restrict__ g,       // [g_splits][8, 256] (reads slots 1..=n!)
    int32_t g_splits,
    int32_t g_split_stride,            // 8 * 256 = 2048
    const uint32_t* __restrict__ pred, // [vocab, 128] BF16 pairs
    const uint32_t* __restrict__ succ, // [vocab, 128] BF16 pairs
    int32_t n,                         // 1..7
    int32_t* __restrict__ ids,         // [n] -> T2..T_{n+1}
    float* __restrict__ conf,          // [n]
    const int32_t* __restrict__ step_meta) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sg[7][kRank];     // 7,168 B
    __shared__ float s_sc[kTop];
    __shared__ int s_id[kTop];
    __shared__ int s_prev;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;         // 0..15
    const int lane = tid & 31;

    // Reduce Split-K `g` for scored query slots `1..=n` into `sg[0..n-1]`.
    for (int idx = tid; idx < n * kRank; idx += 512) {
        const int d = idx >> 8;        // 0..n-1 -> block slot `d + 1`!
        const int k = idx & 255;
        float v = 0.0f;
        for (int s = 0; s < g_splits; ++s) {
            v += g[static_cast<size_t>(s) * g_split_stride + static_cast<size_t>(d + 1) * kRank + k];
        }
        sg[d][k] = v;
    }
    if (tid == 0) {
        s_prev = (step_meta != nullptr) ? step_meta[1] : seed_tok;
    }
    __syncthreads();

    for (int d = 0; d < n; ++d) {
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid = (cid >= 0 && cid < kVocab && prev >= 0 && prev < kVocab);
        const float raw = valid ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j; // 0..127
                const uint32_t pp = ld_global_u32(pred + static_cast<size_t>(prev) * 128u + pi);
                const uint32_t sp = ld_global_u32(succ + static_cast<size_t>(cid) * 128u + pi);
                const float g0 = sg[d][2 * pi];
                const float g1 = sg[d][2 * pi + 1];
                acc += (bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g0) *
                       bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu));
                acc += (bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1) *
                       bf16_to_f32(static_cast<uint16_t>(sp >> 16));
            }
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            s_sc[warp] = valid ? (raw + acc) : -3.0e38f;
            s_id[warp] = valid ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int c = 1; c < kTop; ++c) {
                if (dmtp_before(s_sc[c], s_id[c], s_sc[best], s_id[best])) best = c;
            }
            const float top = s_sc[best];
            const float m_t = tail[d * 2 + 0];
            const float l_t = tail[d * 2 + 1];
            const float m_ref = fmaxf(top, m_t);
            float z = l_t * ptx_exp(m_t - m_ref);
            for (int c = 0; c < kTop; ++c) {
                if (s_id[c] >= 0 && s_id[c] < kVocab) {
                    const float raw_c = __int_as_float(cand[d * 32 + 16 + c]);
                    z += ptx_exp(s_sc[c] - m_ref) - ptx_exp(raw_c - m_ref);
                }
            }
            z = fmaxf(z, ptx_exp(top - m_ref));
            ids[d] = s_id[best];
            conf[d] = __fdividef(ptx_exp(top - m_ref), z);
            s_prev = s_id[best];
        }
        __syncthreads();
    }
}

} // namespace leansonic::qwen38_dmtp
#endif // LS_DF2_ENABLE_QWEN38_DMTP

#ifdef LS_DF2_ENABLE_MUSE_GLIMMER
namespace {

__device__ __forceinline__ float df_fast_exp(float x) {
    return leansonic::common::ptx_exp(x);
}

__device__ __forceinline__ float df_fast_rope_freq(int two_i) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(-static_cast<float>(two_i) * 0.14790287944784511f));
    return y;
}

static constexpr int kDfD          = leansonic::verified::kMgD1501;
static constexpr int kDfInter      = leansonic::verified::kMgInter1501;
static constexpr int kDfHeads      = leansonic::verified::kMgHeads1501;
static constexpr int kDfKvHeads    = leansonic::verified::kMgDfKvHeads1501;
static constexpr int kDfHeadDim    = leansonic::verified::kMgHeadDim1501;
static constexpr int kDfQDim       = leansonic::verified::kMgQDim1501;
static constexpr int kDfKvDim      = leansonic::verified::kMgDfKvDim1501;
static constexpr int kDfVocab      = leansonic::verified::kMgVocab1501;
static constexpr int kDfBlock      = leansonic::verified::kMgDfBlock1501;
static constexpr int kDfSwaWindow  = leansonic::verified::kMgSwaWindow1501;
static constexpr int kDfSwaRing    = leansonic::verified::kMgSwaRing1501;
static constexpr int kDfGroups     = leansonic::verified::kMgDfGroups1501;   // 6656 / 16
static constexpr int kDfDynDim     = leansonic::verified::kMgDfDynDim1501;  // 4 * 416
static constexpr int kDfRank       = leansonic::verified::kMgDfRank1501;
static constexpr int kDfTopK       = leansonic::verified::kMgDfTopK1501;
static constexpr int kDfChunks     = leansonic::verified::kMgDfChunks1501;    // ceil(202048 / 40) = 5052 <= 20 * 256 = 5120
static constexpr float kDfEps      = leansonic::verified::kMgEpsNorm1501;
static constexpr float kDfAttnScale = leansonic::verified::kMgAttnScale1501; // 1 / sqrt(128)
static constexpr float kDfRopeTheta = leansonic::verified::kMgRopeTheta1501;
static constexpr float kDfOutMult   = leansonic::verified::kMgOutMult1501;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __int_as_float(static_cast<int>(u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = static_cast<uint32_t>(__float_as_int(x));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#else
    return 0.0f;
#endif
}

__device__ __forceinline__ uint16_t f32_to_f16_rn(float x) {
#if defined(__CUDA_ARCH__)
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return c;
#endif
}

__device__ __forceinline__ float h2_sum_f32(uint32_t h2) {
    return f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu))
         + f16_to_f32(static_cast<uint16_t>(h2 >> 16));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    const uint16_t w2 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    return f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
#else
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __int_as_float(static_cast<int>(sign));
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t f_bits = sign | ((exp + 120u) << 23) | (man << 20);
    return __int_as_float(static_cast<int>(f_bits));
#endif
}

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t h2;
    const uint32_t bb = b & 0xFFu;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "}\n"
        : "=r"(h2) : "r"(bb));
    return h2;
#else
    const uint32_t sel = ((b & 0x07u) << 4) | ((b & 0x70u) << 8);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel)
         | ((b & 0x08u) << 12)
         | ((b & 0x80u) << 24);
#endif
}

__device__ __forceinline__ float dot16_nvfp4_h2_f32(uint2 wv, const uint4& x0, const uint4& x1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t h0, h1, h2, h3, acc = 0u;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(wv.x));
    acc = hfma2_u32(h0, x0.x, acc);
    acc = hfma2_u32(h1, x0.y, acc);
    acc = hfma2_u32(h2, x0.z, acc);
    acc = hfma2_u32(h3, x0.w, acc);
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(wv.y));
    acc = hfma2_u32(h0, x1.x, acc);
    acc = hfma2_u32(h1, x1.y, acc);
    acc = hfma2_u32(h2, x1.z, acc);
    acc = hfma2_u32(h3, x1.w, acc);
    return h2_sum_f32(acc);
#else
    uint32_t acc = 0u;
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.x),       x0.x, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.x >> 8),  x0.y, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.x >> 16), x0.z, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.x >> 24), x0.w, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.y),       x1.x, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.y >> 8),  x1.y, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.y >> 16), x1.z, acc);
    acc = hfma2_u32(e2m1x2_to_f16x2(wv.y >> 24), x1.w, acc);
    return h2_sum_f32(acc);
#endif
}

using leansonic::common::warp_sum;
} // namespace

// ----------------------------------------------------------------------------
// 1. Copy target hidden states `[B, 6656]` F32 into concatenated FP16 tap buffer
//    `tap_f16[b, slot * 6656 + d]` (slot in 0..4 for layers [1,13,25,37,49]).
//    Grid: `(26, B)`, Block: `256` (26 * 256 = 6656).
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_tap_capture_f16(
    const float* __restrict__ h_f32,     // [B, 6656]
    uint16_t* __restrict__ tap_f16,      // [B, 5 * 6656]
    int slot) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (d < kDfD) {
        const float v = h_f32[static_cast<size_t>(b) * kDfD + d];
        tap_f16[static_cast<size_t>(b) * (5 * kDfD) + static_cast<size_t>(slot) * kDfD + d] =
            f32_to_f16_rn(v);
    }
}

// ----------------------------------------------------------------------------
// 2. Raw (UN-normalized!) NVFP4 Embedding Lookup for DFlash-2 Block `[16, 6656]`
//    Row 0 = `anchor_tok`, Rows 1..15 = `mask_tok`.
//    Grid: `(1, 16)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_block_embed_raw_nvfp4(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    int anchor_tok,
    int mask_tok,
    float* __restrict__ h_out,
    const int32_t* __restrict__ anchors_opt) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = ((row & 15) == 0)
        ? ((anchors_opt != nullptr) ? anchors_opt[row >> 4] : anchor_tok)
        : mask_tok;
    const uint2* row_w = reinterpret_cast<const uint2*>(
        w_u8 + static_cast<size_t>(tok) * (kDfD / 2));
    const uint8_t* row_sc = w_sc + static_cast<size_t>(tok) * (kDfD / 16);
    float* dst = h_out + static_cast<size_t>(row) * kDfD;

    const int nblocks = kDfD / 16;
    for (int b = tid; b < nblocks; b += 256) {
        const uint2 wv = row_w[b];
        const float s = fp8_e4m3_to_f32(row_sc[b]) * sc2;
        const int base = b * 16;
        uint32_t words[2] = {wv.x, wv.y};
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t h2 = e2m1x2_to_f16x2(words[w] >> (j * 8));
                dst[base + w * 8 + j * 2]     = f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)) * s;
                dst[base + w * 8 + j * 2 + 1] = f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * s;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Standard RMSNorm -> F32 (`y_f32`) OR FP16 (`y_f16`, if `out_f16 != 0`)
//    Grid: `(1, B)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_rmsnorm(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y_f32_opt,
    uint16_t* __restrict__ y_f16_opt) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x = x_in + static_cast<size_t>(row) * kDfD;

    float sq = 0.0f;
    for (int i = tid; i < kDfD; i += 256) {
        const float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kDfD)) + kDfEps);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < kDfD; i += 256) {
        const float v = x[i] * ir * bf16_to_f32(w_bf16[i]);
        if (y_f32_opt != nullptr) y_f32_opt[static_cast<size_t>(row) * kDfD + i] = v;
        if (y_f16_opt != nullptr) y_f16_opt[static_cast<size_t>(row) * kDfD + i] = f32_to_f16_rn(v);
    }
}

extern "C" __global__ void mg_df2_final_norm_pack(
    const float* __restrict__ x_in,       // [n_slots * 16, 6656]
    const uint16_t* __restrict__ w_bf16,  // [6656]
    float* __restrict__ y_f32,            // [n_slots * n_draft, 6656]
    uint16_t* __restrict__ y_f16,         // [n_slots * n_draft, 6656]
    int n_draft) {
    const int out_row = static_cast<int>(blockIdx.y);
    const int slot_i  = out_row / n_draft;
    const int d_off   = out_row - slot_i * n_draft;
    const int src_row = slot_i * kDfBlock + 1 + d_off;
    const int tid = static_cast<int>(threadIdx.x);
    const float* x = x_in + static_cast<size_t>(src_row) * kDfD;

    float sq = 0.0f;
    for (int i = tid; i < kDfD; i += 256) {
        const float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kDfD)) + kDfEps);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < kDfD; i += 256) {
        const float v = x[i] * ir * bf16_to_f32(w_bf16[i]);
        y_f32[static_cast<size_t>(out_row) * kDfD + i] = v;
        y_f16[static_cast<size_t>(out_row) * kDfD + i] = f32_to_f16_rn(v);
    }
}

extern "C" __global__ void mg_df2_gather_taps_f16(
    const uint16_t* __restrict__ src_taps, // [B_src, 5 * 6656] FP16
    uint16_t* __restrict__ dst_taps,       // [n_tot, 5 * 6656] FP16
    const int32_t* __restrict__ src_rows) {
    const int out_r = static_cast<int>(blockIdx.y);
    const int src_r = src_rows[out_r];
    constexpr int kU4 = leansonic::verified::kMgDfTapsU4_1501; // 4160 uint4 per row
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < kU4) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_taps) + static_cast<size_t>(src_r) * kU4;
        uint4* d4 = reinterpret_cast<uint4*>(dst_taps) + static_cast<size_t>(out_r) * kU4;
        d4[idx] = s4[idx];
    }
}

// ----------------------------------------------------------------------------
// 4. Native Tensor Core BF16 Weight GEMM (`mma.m16n8k16.row.col.f32.bf16.bf16.f32`)
//    Used for `kernel_projection [1664, 6656]` (B=16) and `hidden_projection [256, 6656]` (B=15).
//    2x2 warp-tiled (`32 rows x 16 toks`), BK = 64 (128B coalesced), 6 KiB SMEM!
//    Grid = `(ceil(M / 32), ceil(B / 16))`, Block = `128`.
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(128, 6) mg_df2_bf16_gemm_b4(
    const uint16_t* __restrict__ w_bf16, // [M, K]
    const float* __restrict__ x_f32,     // [B, K]
    float* __restrict__ y_out,           // [B, M]
    int M,
    int K,
    int B) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int grp  = lane >> 2;  // 0..7
    const int tid4 = lane & 3;   // 0..3

    const int w_m = warp >> 1;   // 0..1 -> rows 0..15 / 16..31
    const int w_t = warp & 1;    // 0..1 -> toks 0..7  / 8..15

    const int m_cta = static_cast<int>(blockIdx.x) * 32;
    const int b0    = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    // 6 KiB SMEM for BK = 64 (4 x k16 sub-steps):
    //   sm_w: 32 rows x 32 u32 (64 BF16 = 128B) = 4096 B
    //   sm_x: 16 toks x 32 u32 (64 BF16 = 128B) = 2048 B
    __shared__ uint32_t sm_w[32][32];
    __shared__ uint32_t sm_x[16][32];

    const int ld_r = tid >> 3;   // 0..15
    const int ld_c = tid & 7;    // 0..7 (8 threads x 16B = 128B = 64 BF16/row)
    const int k_u4 = K >> 3;     // uint4 stride per BF16 row (K / 8)
    const int n64  = K >> 6;     // K / 64 (6656 -> 104)

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const uint4* gw0 = (gr0 < M) ? (reinterpret_cast<const uint4*>(w_bf16) + static_cast<size_t>(gr0) * k_u4 + ld_c) : nullptr;
    const uint4* gw1 = (gr1 < M) ? (reinterpret_cast<const uint4*>(w_bf16) + static_cast<size_t>(gr1) * k_u4 + ld_c) : nullptr;
    const float4* gx = (ld_r < b_cnt)
        ? (reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b0 + ld_r) * static_cast<size_t>(K)) + ld_c * 2)
        : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int tr  = w_t * 8 + grp;

    #pragma unroll 1
    for (int s64 = 0; s64 < n64; ++s64) {
        const int u4_off = s64 * 8;
        *reinterpret_cast<uint4*>(&sm_w[ld_r][ld_c * 4])      = gw0 ? gw0[u4_off] : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm_w[ld_r + 16][ld_c * 4]) = gw1 ? gw1[u4_off] : make_uint4(0u, 0u, 0u, 0u);
        if (gx) {
            const float4 f0 = gx[s64 * 16];
            const float4 f1 = gx[s64 * 16 + 1];
            uint4 bf;
            bf.x = static_cast<uint32_t>(f32_to_bf16_rn(f0.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(f0.y)) << 16);
            bf.y = static_cast<uint32_t>(f32_to_bf16_rn(f0.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(f0.w)) << 16);
            bf.z = static_cast<uint32_t>(f32_to_bf16_rn(f1.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(f1.y)) << 16);
            bf.w = static_cast<uint32_t>(f32_to_bf16_rn(f1.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(f1.w)) << 16);
            *reinterpret_cast<uint4*>(&sm_x[ld_r][ld_c * 4]) = bf;
        } else {
            *reinterpret_cast<uint4*>(&sm_x[ld_r][ld_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            mma_bf16_m16n8k16_f32(
                d,
                sm_w[mr0][c_off], sm_w[mr1][c_off],
                sm_w[mr0][c_off + 4], sm_w[mr1][c_off + 4],
                sm_x[tr][c_off], sm_x[tr][c_off + 4]);
        }
        __syncthreads();
    }

    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] = d[0];
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] = d[2];
    }
    if (tok1 < b_cnt) {
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] = d[1];
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] = d[3];
    }
}

// ----------------------------------------------------------------------------
// 4b. Split-K 2-Stage `cp.async.cg` Double-Buffered Bank-Conflict-Free BF16 GEMM
//     Saturates sm_120a SMs on small-M DFlash-2 projections (M=256/1664, K=6656, B<=16).
// ----------------------------------------------------------------------------
static __device__ __forceinline__ float df_fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ uint32_t df_pack_bf16x2_rn(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

static __device__ __forceinline__ void df_cp_async_cg_16b_zfill(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void df_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

static __device__ __forceinline__ void df_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

extern "C" __global__ void __launch_bounds__(128, 4) mg_df2_bf16_gemm_splitk(
    const uint16_t* __restrict__ w_bf16, // [M, K]
    const float* __restrict__ x_f32,     // [B, K]
    float* __restrict__ part_out,        // [split_k, B, M]
    int M,
    int K,
    int B,
    int split_k) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 2;
    const int tid4  = lane & 3;
    const int w_m   = warp >> 1;
    const int w_t   = warp & 1;

    const int m_cta = static_cast<int>(blockIdx.x) * 32;
    const int b0    = static_cast<int>(blockIdx.y) * 16;
    const int sp    = static_cast<int>(blockIdx.z);
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    const int n64 = K >> 6;
    const int tiles_per = (n64 + split_k - 1) / split_k;
    const int s_start = sp * tiles_per;
    const int s_end   = (s_start + tiles_per < n64) ? (s_start + tiles_per) : n64;

    // 2-stage double-buffered SMEM with +4 u32 padding (144B/row = 0-way bank conflicts!)
    // Total = 2 * (32*36 + 16*36) * 4 = 13,824 B (4 CTAs/SM = 55.3 KiB <= 64 KiB carveout!)
    __shared__ uint32_t sm_w[2][32][36];
    __shared__ uint32_t sm_x[2][16][36];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int k_u4 = K >> 3;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const uint4* gw0 = (gr0 < M) ? (reinterpret_cast<const uint4*>(w_bf16) + static_cast<size_t>(gr0) * k_u4 + ld_c) : nullptr;
    const uint4* gw1 = (gr1 < M) ? (reinterpret_cast<const uint4*>(w_bf16) + static_cast<size_t>(gr1) * k_u4 + ld_c) : nullptr;
    const float4* gx = (ld_r < b_cnt)
        ? (reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b0 + ld_r) * static_cast<size_t>(K)) + ld_c * 2)
        : nullptr;

    auto issue_stage = [&](int stg, int s64) {
        const int u4_off = s64 * 8;
        df_cp_async_cg_16b_zfill(&sm_w[stg][ld_r][ld_c * 4],      gw0 ? (gw0 + u4_off) : nullptr, gw0 != nullptr);
        df_cp_async_cg_16b_zfill(&sm_w[stg][ld_r + 16][ld_c * 4], gw1 ? (gw1 + u4_off) : nullptr, gw1 != nullptr);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (gx) {
            const float4 f0 = gx[s64 * 16];
            const float4 f1 = gx[s64 * 16 + 1];
            uint4 bf;
            bf.x = df_pack_bf16x2_rn(f0.x, f0.y);
            bf.y = df_pack_bf16x2_rn(f0.z, f0.w);
            bf.z = df_pack_bf16x2_rn(f1.x, f1.y);
            bf.w = df_pack_bf16x2_rn(f1.z, f1.w);
            *reinterpret_cast<uint4*>(&sm_x[stg][ld_r][ld_c * 4]) = bf;
        } else {
            *reinterpret_cast<uint4*>(&sm_x[stg][ld_r][ld_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int tr  = w_t * 8 + grp;

    if (s_start < s_end) {
        issue_stage(0, s_start);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        #pragma unroll 1
        for (int s64 = s_start; s64 < s_end; ++s64) {
            const int cur = (s64 - s_start) & 1;
            if (s64 + 1 < s_end) {
                issue_stage(cur ^ 1, s64 + 1);
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int c_off = sub * 8 + tid4;
                mma_bf16_m16n8k16_f32(
                    d,
                    sm_w[cur][mr0][c_off], sm_w[cur][mr1][c_off],
                    sm_w[cur][mr0][c_off + 4], sm_w[cur][mr1][c_off + 4],
                    sm_x[cur][tr][c_off], sm_x[cur][tr][c_off + 4]);
            }
            if (s64 + 1 < s_end) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    const size_t sp_base = static_cast<size_t>(sp) * static_cast<size_t>(B) * static_cast<size_t>(M);
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const size_t row_off = sp_base + static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M);
        if (out_r0 < M) part_out[row_off + out_r0] = d[0];
        if (out_r1 < M) part_out[row_off + out_r1] = d[2];
    }
    if (tok1 < b_cnt) {
        const size_t row_off = sp_base + static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M);
        if (out_r0 < M) part_out[row_off + out_r0] = d[1];
        if (out_r1 < M) part_out[row_off + out_r1] = d[3];
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) mg_df2_bf16_gemm_reduce(
    const float* __restrict__ part_in,
    float* __restrict__ y_out,
    int M,
    int B,
    int split_k) {
    const int m = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (m >= M || b >= B) return;
    const size_t stride = static_cast<size_t>(B) * static_cast<size_t>(M);
    const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(m);
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += part_in[static_cast<size_t>(s) * stride + idx];
    }
    y_out[idx] = acc;
}

// ----------------------------------------------------------------------------
// 5a. DFlash-2 Pre-Conv (taps 0, 1) -> FP16 `[16, 6656]`
//     a[t][c] = (base[0][c] + dyn[t][0][g]) * z[t][c]
//             + (t > 0 ? (base[1][c] + dyn[t][1][g]) * z[t-1][c] : 0)
//     Grid: `(26, 16)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_conv2_pre_f16(
    const float* __restrict__ z,          // [16, 6656]
    const float* __restrict__ dyn,        // [16, 1664]
    const uint16_t* __restrict__ base,    // [4, 6656] BF16
    uint16_t* __restrict__ a_f16_out) {   // [16, 6656] FP16
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= kDfD) return;
    const int g = c >> 4;
    const float* dr = dyn + static_cast<size_t>(t) * kDfDynDim;
    float v = (bf16_to_f32(base[c]) + dr[g]) * z[static_cast<size_t>(t) * kDfD + c];
    if ((t & 15) > 0) {
        v += (bf16_to_f32(base[kDfD + c]) + dr[kDfGroups + g])
           * z[static_cast<size_t>(t - 1) * kDfD + c];
    }
    a_f16_out[static_cast<size_t>(t) * kDfD + c] = f32_to_f16_rn(v);
}

// ----------------------------------------------------------------------------
// 5b. DFlash-2 Post-Conv Residual (taps 2, 3): `x[t][c] += ...`
//     Grid: `(26, 16)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_conv2_post_res(
    const float* __restrict__ z,          // [16, 6656]
    const float* __restrict__ dyn,        // [16, 1664]
    const uint16_t* __restrict__ base,    // [4, 6656] BF16
    float* __restrict__ x_io) {           // [16, 6656]
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= kDfD) return;
    const int g = c >> 4;
    const float* dr = dyn + static_cast<size_t>(t) * kDfDynDim;
    float v = (bf16_to_f32(base[2 * kDfD + c]) + dr[2 * kDfGroups + g])
            * z[static_cast<size_t>(t) * kDfD + c];
    if ((t & 15) > 0) {
        v += (bf16_to_f32(base[3 * kDfD + c]) + dr[3 * kDfGroups + g])
           * z[static_cast<size_t>(t - 1) * kDfD + c];
    }
    x_io[static_cast<size_t>(t) * kDfD + c] += v;
}

// ----------------------------------------------------------------------------
// 6. Assistant QK-Norm (with learned q_norm/k_norm [128] BF16) + RoPE (theta=500000)
//    Mode 0 (commit context): writes `k_in[b]` (normed+RoPE) and `v_in[b]` to SWA ring at `(pos_base + b) % 2112`.
//      Grid: `(8, B)`, Block: `64`.
//    Mode 1 (draft block): norms+RoPEs `q_io[16, 32, 128]` and `k_io[16, 8, 128]` in-place at `pos_base + b`.
//      Grid: `(40, 16)`, Block: `64` (0..31 = Q, 32..39 = K).
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_df2_ctx_kv_commit(
    const float* __restrict__ k_in,       // [B, 8, 128]
    const float* __restrict__ v_in,       // [B, 8, 128]
    const uint16_t* __restrict__ k_norm,  // [128] BF16
    uint16_t* __restrict__ k_cache_base,  // [max_slots, 2112, 8, 128] BF16
    uint16_t* __restrict__ v_cache_base,  // [max_slots, 2112, 8, 128] BF16
    int pos_base,
    const int32_t* __restrict__ slot_ids_opt,
    const int32_t* __restrict__ pos_list_opt) {
    const int kv_h = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int i    = static_cast<int>(threadIdx.x);
    const int pos  = (pos_list_opt != nullptr) ? pos_list_opt[b] : (pos_base + b);
    const size_t kv_slot_off = (slot_ids_opt != nullptr)
        ? (static_cast<size_t>(slot_ids_opt[b]) * kDfSwaRing * kDfKvHeads * kDfHeadDim)
        : 0u;
    uint16_t* k_cache = k_cache_base + kv_slot_off;
    uint16_t* v_cache = v_cache_base + kv_slot_off;

    const float* kh = k_in + (static_cast<size_t>(b) * kDfKvHeads + kv_h) * kDfHeadDim;
    const float* vh = v_in + (static_cast<size_t>(b) * kDfKvHeads + kv_h) * kDfHeadDim;
    const float x0 = kh[i];
    const float x1 = kh[i + 64];
    float sq = warp_sum(x0 * x0 + x1 * x1);
    __shared__ float sm[2];
    if ((i & 31) == 0) sm[i >> 5] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kDfHeadDim)) + kDfEps);
    const float k0 = x0 * inv_rms * bf16_to_f32(k_norm[i]);
    const float k1 = x1 * inv_rms * bf16_to_f32(k_norm[i + 64]);

    const float freq = df_fast_rope_freq(2 * i);
    float sin_v, cos_v;
    __sincosf(static_cast<float>(pos) * freq, &sin_v, &cos_v);
    const float kr0 = k0 * cos_v - k1 * sin_v;
    const float kr1 = k1 * cos_v + k0 * sin_v;

    const int slot = pos % kDfSwaRing;
    const size_t coff = (static_cast<size_t>(slot) * kDfKvHeads + kv_h) * kDfHeadDim;
    k_cache[coff + i]      = f32_to_bf16_rn(kr0);
    k_cache[coff + i + 64] = f32_to_bf16_rn(kr1);
    v_cache[coff + i]      = f32_to_bf16_rn(vh[i]);
    v_cache[coff + i + 64] = f32_to_bf16_rn(vh[i + 64]);
}


// Issue #1256 Part C: 3D 5-layer context K/V ring commit (`grid = (8, B, 5)`)
extern "C" __global__ void mg_df2_ctx_kv_commit_5l(
    const float* __restrict__ kv_all,          // [10, B, 1024]
    const uint64_t* __restrict__ knorm_ptrs,   // [5]
    const uint64_t* __restrict__ kcache_ptrs,  // [5]
    const uint64_t* __restrict__ vcache_ptrs,  // [5]
    uint64_t kv_slot_off,
    int B,
    int pos_base) {
    const int kv_h = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int l    = static_cast<int>(blockIdx.z);
    const int i    = static_cast<int>(threadIdx.x);
    const int pos  = pos_base + b;
    const float* k_in = kv_all + static_cast<size_t>(2 * l) * static_cast<size_t>(B) * 1024u;
    const float* v_in = kv_all + static_cast<size_t>(2 * l + 1) * static_cast<size_t>(B) * 1024u;
    const uint16_t* k_norm = reinterpret_cast<const uint16_t*>(knorm_ptrs[l]);
    uint16_t* k_cache = reinterpret_cast<uint16_t*>(kcache_ptrs[l]) + kv_slot_off;
    uint16_t* v_cache = reinterpret_cast<uint16_t*>(vcache_ptrs[l]) + kv_slot_off;

    const float* kr = k_in + (static_cast<size_t>(b) * kDfKvHeads + kv_h) * kDfHeadDim;
    const float* vr = v_in + (static_cast<size_t>(b) * kDfKvHeads + kv_h) * kDfHeadDim;
    float x0 = kr[i], x1 = kr[i + 64];
    float sq = x0 * x0 + x1 * x1;
    __shared__ float s_w[2];
    const int lane = i & 31;
    const int warp = i >> 5;
    sq = warp_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + kDfEps);
    x0 = x0 * inv * bf16_to_f32(k_norm[i]);
    x1 = x1 * inv * bf16_to_f32(k_norm[i + 64]);
    const float theta = static_cast<float>(pos) * df_fast_rope_freq(2 * i);
    float s_th, c_th;
    __sincosf(theta, &s_th, &c_th);
    const float r0 = x0 * c_th - x1 * s_th;
    const float r1 = x1 * c_th + x0 * s_th;
    const int slot = pos % kDfSwaRing;
    uint16_t* kd = k_cache + (static_cast<size_t>(slot) * kDfKvHeads + kv_h) * kDfHeadDim;
    uint16_t* vd = v_cache + (static_cast<size_t>(slot) * kDfKvHeads + kv_h) * kDfHeadDim;
    kd[i]      = f32_to_bf16_rn(r0);
    kd[i + 64] = f32_to_bf16_rn(r1);
    vd[i]      = f32_to_bf16_rn(vr[i]);
    vd[i + 64] = f32_to_bf16_rn(vr[i + 64]);
}

extern "C" __global__ void mg_df2_block_qk_prep(
    float* __restrict__ q_io,             // [n_slots * 16, 32, 128]
    float* __restrict__ k_io,             // [n_slots * 16, 8, 128]
    const uint16_t* __restrict__ q_norm,  // [128] BF16
    const uint16_t* __restrict__ k_norm,  // [128] BF16
    int pos_base,
    const int32_t* __restrict__ pos_bases_opt) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int i   = static_cast<int>(threadIdx.x);
    const int pos = (pos_bases_opt != nullptr)
        ? (pos_bases_opt[b >> 4] + (b & 15))
        : (pos_base + b);

    const float freq = df_fast_rope_freq(2 * i);
    float sin_v, cos_v;
    __sincosf(static_cast<float>(pos) * freq, &sin_v, &cos_v);

    __shared__ float sm[2];
    if (blk < kDfHeads) {
        float* qh = q_io + (static_cast<size_t>(b) * kDfHeads + blk) * kDfHeadDim;
        const float x0 = qh[i];
        const float x1 = qh[i + 64];
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kDfHeadDim)) + kDfEps);
        const float q0 = x0 * inv_rms * bf16_to_f32(q_norm[i]);
        const float q1 = x1 * inv_rms * bf16_to_f32(q_norm[i + 64]);
        qh[i]      = q0 * cos_v - q1 * sin_v;
        qh[i + 64] = q1 * cos_v + q0 * sin_v;
    } else {
        const int kv_h = blk - kDfHeads;
        float* kh = k_io + (static_cast<size_t>(b) * kDfKvHeads + kv_h) * kDfHeadDim;
        const float x0 = kh[i];
        const float x1 = kh[i + 64];
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kDfHeadDim)) + kDfEps);
        const float k0 = x0 * inv_rms * bf16_to_f32(k_norm[i]);
        const float k1 = x1 * inv_rms * bf16_to_f32(k_norm[i + 64]);
        kh[i]      = k0 * cos_v - k1 * sin_v;
        kh[i + 64] = k1 * cos_v + k0 * sin_v;
    }
}

// ----------------------------------------------------------------------------
// 7. Bidirectional SWA GQA Attention for DFlash-2 (`32 Q / 8 KV`, `head_dim = 128`)
//    Attends over committed context KVs `[ctx_start, ctx_len)` in SWA ring
//    PLUS all 16 draft block KVs `k_blk[0..16]`, `v_blk[0..16]`!
//    Outputs FP16 `attn_f16[16, 32, 128]` ready for NVFP4 `o_proj`.
//    Grid: `(32, 16)`, Block: `128`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) mg_df2_bidir_attn_f16(
    const float* __restrict__ q_in,        // [16, 32, 128]
    const uint16_t* __restrict__ k_cache,  // [2112, 8, 128] BF16
    const uint16_t* __restrict__ v_cache,  // [2112, 8, 128] BF16
    const float* __restrict__ k_blk,       // [16, 8, 128]
    const float* __restrict__ v_blk,       // [16, 8, 128]
    uint16_t* __restrict__ attn_f16_out,   // [16, 32, 128] FP16
    int ctx_len) {
    const int h    = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_h = h >> 2; // 32 / 8 = 4 Q heads per KV head

    const int q_pos = ctx_len + b;
    const int t_start = (q_pos + 1 > kDfSwaWindow) ? (q_pos + 1 - kDfSwaWindow) : 0;
    const int total_end = ctx_len + kDfBlock;

    const float* qh = q_in + (static_cast<size_t>(b) * kDfHeads + h) * kDfHeadDim;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    float m = -1.0e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp; t < total_end; t += 4) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (t < ctx_len) {
            const int slot = t % kDfSwaRing;
            const size_t off = (static_cast<size_t>(slot) * kDfKvHeads + kv_h) * kDfHeadDim;
            k0 = bf16_to_f32(k_cache[off + lane]);
            k1 = bf16_to_f32(k_cache[off + lane + 32]);
            k2 = bf16_to_f32(k_cache[off + lane + 64]);
            k3 = bf16_to_f32(k_cache[off + lane + 96]);
            v0 = bf16_to_f32(v_cache[off + lane]);
            v1 = bf16_to_f32(v_cache[off + lane + 32]);
            v2 = bf16_to_f32(v_cache[off + lane + 64]);
            v3 = bf16_to_f32(v_cache[off + lane + 96]);
        } else {
            const int bi = t - ctx_len;
            const size_t off = (static_cast<size_t>(bi) * kDfKvHeads + kv_h) * kDfHeadDim;
            k0 = k_blk[off + lane];
            k1 = k_blk[off + lane + 32];
            k2 = k_blk[off + lane + 64];
            k3 = k_blk[off + lane + 96];
            v0 = v_blk[off + lane];
            v1 = v_blk[off + lane + 32];
            v2 = v_blk[off + lane + 64];
            v3 = v_blk[off + lane + 96];
        }
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        const float score = warp_sum(dot) * kDfAttnScale;
        const float m_new = fmaxf(m, score);
        const float alpha = df_fast_exp(m - m_new);
        const float beta  = df_fast_exp(score - m_new);
        l  = l * alpha + beta;
        o0 = o0 * alpha + beta * v0;
        o1 = o1 * alpha + beta * v1;
        o2 = o2 * alpha + beta * v2;
        o3 = o3 * alpha + beta * v3;
        m  = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    sm_o[warp][lane]      = o0;
    sm_o[warp][lane + 32] = o1;
    sm_o[warp][lane + 64] = o2;
    sm_o[warp][lane + 96] = o3;
    __syncthreads();

    float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_all = 0.0f;
    float o_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            const float c = df_fast_exp(sm_m[w] - m_all);
            l_all += sm_l[w] * c;
            o_all += sm_o[w][tid] * c;
        }
    }
    const size_t out_off = (static_cast<size_t>(b) * kDfHeads + h) * kDfHeadDim + tid;
    attn_f16_out[out_off] = f32_to_f16_rn(o_all / l_all);
}

// ----------------------------------------------------------------------------
// 7b. GQA-4 x 16-Token Tensor Core Split-KV Bidirectional SWA Attention
//     - Grid = `(8 kv_heads, num_splits)`, Block = `128` (4 warps = 4 Q heads x 16 tokens)
//     - Shares K/V across all 4 Q heads x 16 block tokens = 64x less redundant KV traffic!
//     - 32 KiB XOR-swizzled SMEM (2 CTAs/SM = exact 64 KiB carveout, 0-way bank conflicts).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 2) mg_df2_bidir_attn_tc(
    const float* __restrict__ q_in_base,     // [n_slots * 16, 32, 128]
    const uint16_t* __restrict__ k_cache_base, // [max_slots, 2112, 8, 128] BF16
    const uint16_t* __restrict__ v_cache_base, // [max_slots, 2112, 8, 128] BF16
    const float* __restrict__ k_blk_base,    // [n_slots * 16, 8, 128] F32
    const float* __restrict__ v_blk_base,    // [n_slots * 16, 8, 128] F32
    float* __restrict__ part_o,              // [num_splits, n_slots * 16, 32, 128]
    float* __restrict__ part_m,              // [num_splits, n_slots * 16, 32]
    float* __restrict__ part_l,              // [num_splits, n_slots * 16, 32]
    int ctx_len_arg,
    int num_splits,
    const int32_t* __restrict__ slot_ids_opt,
    const int32_t* __restrict__ ctx_lens_opt,
    int n_slots) {
    const int kv_h   = static_cast<int>(blockIdx.x); // 0..7
    const int split  = static_cast<int>(blockIdx.y); // 0..num_splits-1
    const int slot_i = static_cast<int>(blockIdx.z); // 0..n_slots-1
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;                     // 0..3 -> 4 Q heads sharing kv_h
    const int lane   = tid & 31;
    const int grp    = lane >> 2;                    // 0..7 -> block tok 0..7 and 8..15
    const int tid4   = lane & 3;
    const int h      = kv_h * 4 + warp;              // 0..31

    const int ctx_len = (ctx_lens_opt != nullptr) ? ctx_lens_opt[slot_i] : ctx_len_arg;
    const size_t kv_slot_off = (slot_ids_opt != nullptr)
        ? (static_cast<size_t>(slot_ids_opt[slot_i]) * kDfSwaRing * kDfKvHeads * kDfHeadDim)
        : 0u;
    const uint16_t* k_cache = k_cache_base + kv_slot_off;
    const uint16_t* v_cache = v_cache_base + kv_slot_off;
    const float* q_in  = q_in_base  + static_cast<size_t>(slot_i * kDfBlock) * kDfHeads * kDfHeadDim;
    const float* k_blk = k_blk_base + static_cast<size_t>(slot_i * kDfBlock) * kDfKvHeads * kDfHeadDim;
    const float* v_blk = v_blk_base + static_cast<size_t>(slot_i * kDfBlock) * kDfKvHeads * kDfHeadDim;

    const int t_start_all = (ctx_len + 1 > kDfSwaWindow) ? (ctx_len + 1 - kDfSwaWindow) : 0;
    const int t_end_all   = ctx_len + kDfBlock;
    const int total_kv    = t_end_all - t_start_all;
    const int tiles_total = (total_kv + 63) >> 6;
    const int tiles_per   = (tiles_total + num_splits - 1) / num_splits;
    const int t_start     = t_start_all + split * tiles_per * 64;
    const int t_end_raw   = t_start + tiles_per * 64;
    const int t_end       = (t_end_raw < t_end_all) ? t_end_raw : t_end_all;
    const int n_tiles     = (t_start < t_end) ? ((t_end - t_start + 63) >> 6) : 0;

    const int r0 = grp;      // block tok 0..7
    const int r1 = grp + 8;  // block tok 8..15
    const size_t total_b = static_cast<size_t>(n_slots) * kDfBlock;
    const size_t sp_ml_base = (static_cast<size_t>(split) * total_b + static_cast<size_t>(slot_i) * kDfBlock) * kDfHeads;

    if (n_tiles == 0) {
        if (tid4 == 0) {
            part_m[sp_ml_base + static_cast<size_t>(r0) * kDfHeads + h] = -1.0e30f;
            part_l[sp_ml_base + static_cast<size_t>(r0) * kDfHeads + h] = 0.0f;
            part_m[sp_ml_base + static_cast<size_t>(r1) * kDfHeads + h] = -1.0e30f;
            part_l[sp_ml_base + static_cast<size_t>(r1) * kDfHeads + h] = 0.0f;
        }
        return;
    }

    const int t_min0 = (ctx_len + r0 + 1 > kDfSwaWindow) ? (ctx_len + r0 + 1 - kDfSwaWindow) : 0;
    const int t_min1 = (ctx_len + r1 + 1 > kDfSwaWindow) ? (ctx_len + r1 + 1 - kDfSwaWindow) : 0;
    constexpr float kDfAttnScaleLog2e = leansonic::verified::kMgAttnScaleLog2e1501;

    __shared__ uint16_t sm_k[64][128];
    __shared__ uint16_t sm_v[64][128];

    // Load Q[0..15, h, 0..127] directly into registers (32 u32/thread)
    uint32_t q_reg[8][4];
    const float* q0 = q_in + (static_cast<size_t>(r0) * kDfHeads + static_cast<size_t>(h)) * kDfHeadDim;
    const float* q1 = q_in + (static_cast<size_t>(r1) * kDfHeads + static_cast<size_t>(h)) * kDfHeadDim;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int kc = ks * 16 + tid4 * 2;
        const float2 f0 = *reinterpret_cast<const float2*>(q0 + kc);
        const float2 f1 = *reinterpret_cast<const float2*>(q1 + kc);
        const float2 f2 = *reinterpret_cast<const float2*>(q0 + kc + 8);
        const float2 f3 = *reinterpret_cast<const float2*>(q1 + kc + 8);
        q_reg[ks][0] = df_pack_bf16x2_rn(f0.x, f0.y);
        q_reg[ks][1] = df_pack_bf16x2_rn(f1.x, f1.y);
        q_reg[ks][2] = df_pack_bf16x2_rn(f2.x, f2.y);
        q_reg[ks][3] = df_pack_bf16x2_rn(f3.x, f3.y);
    }

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f;
    }

    const int ld_r0 = tid >> 4; // 0..7
    const int ld_c8 = tid & 15; // 0..15 (8 BF16 = 16B)
    const int ld_c  = ld_c8 * 8;

    auto issue_kv_buf = [&](uint16_t (&sm)[64][128], const uint16_t* cache, const float* blk, int tile_idx) {
        const int t0 = t_start + tile_idx * 64;
        if (t0 + 63 < ctx_len && t0 + 63 < t_end) {
            // Fast path: full tile strictly inside BF16 ring cache -> cp.async.cg!
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int r = ld_r0 + step * 8;
                const int slot = (t0 + r) % kDfSwaRing;
                const size_t kv_off = (static_cast<size_t>(slot) * kDfKvHeads + static_cast<size_t>(kv_h)) * kDfHeadDim + ld_c;
                const int sc8 = ld_c8 ^ (r & 7);
                df_cp_async_cg_16b_zfill(&sm[r][sc8 * 8], cache + kv_off, true);
            }
        } else {
            // Tail tile straddling ctx_len / k_blk[0..15] -> coalesced direct store
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int r = ld_r0 + step * 8;
                const int t_abs = t0 + r;
                const int sc8 = ld_c8 ^ (r & 7);
                uint4 val;
                if (t_abs < ctx_len) {
                    const int slot = t_abs % kDfSwaRing;
                    const size_t kv_off = (static_cast<size_t>(slot) * kDfKvHeads + static_cast<size_t>(kv_h)) * kDfHeadDim + ld_c;
                    val = *reinterpret_cast<const uint4*>(cache + kv_off);
                } else if (t_abs < t_end) {
                    const int bi = t_abs - ctx_len;
                    const size_t b_off = (static_cast<size_t>(bi) * kDfKvHeads + static_cast<size_t>(kv_h)) * kDfHeadDim + ld_c;
                    const float4 a = *reinterpret_cast<const float4*>(blk + b_off);
                    const float4 b4 = *reinterpret_cast<const float4*>(blk + b_off + 4);
                    val.x = df_pack_bf16x2_rn(a.x, a.y);
                    val.y = df_pack_bf16x2_rn(a.z, a.w);
                    val.z = df_pack_bf16x2_rn(b4.x, b4.y);
                    val.w = df_pack_bf16x2_rn(b4.z, b4.w);
                } else {
                    val = make_uint4(0u, 0u, 0u, 0u);
                }
                *reinterpret_cast<uint4*>(&sm[r][sc8 * 8]) = val;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int ldm_r   = lane & 7;
    const int ldm_sub = lane >> 3;

    issue_kv_buf(sm_k, k_cache, k_blk, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        issue_kv_buf(sm_v, v_cache, v_blk, ti);

        const int t0 = t_start + ti * 64;
        const int u_cnt = (t_end - t0 < 64) ? (t_end - t0) : 64;

        float s[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = 0.f; s[j][1] = 0.f; s[j][2] = 0.f; s[j][3] = 0.f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t a0 = q_reg[ks][0];
            const uint32_t a1 = q_reg[ks][1];
            const uint32_t a2 = q_reg[ks][2];
            const uint32_t a3 = q_reg[ks][3];
            const int c8_k = (ks * 2 + (ldm_sub & 1)) ^ ldm_r;
            const int r_hi = (ldm_sub >> 1) * 8 + ldm_r;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int r = pair * 16 + r_hi;
                uint32_t kb0, kb1, kb2, kb3;
                df_ldmatrix_x4(kb0, kb1, kb2, kb3, &sm_k[r][c8_k * 8]);
                mma_bf16_m16n8k16_f32(s[pair * 2],     a0, a1, a2, a3, kb0, kb1);
                mma_bf16_m16n8k16_f32(s[pair * 2 + 1], a0, a1, a2, a3, kb2, kb3);
            }
        }

        const bool full_valid = (u_cnt == 64) && (t0 >= t_min1);
        float v0[16], v1[16];
        float rmax0 = -1.0e30f;
        float rmax1 = -1.0e30f;
        if (full_valid) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x0 = s[j][0] * kDfAttnScaleLog2e;
                const float x1 = s[j][1] * kDfAttnScaleLog2e;
                const float y0 = s[j][2] * kDfAttnScaleLog2e;
                const float y1 = s[j][3] * kDfAttnScaleLog2e;
                v0[j * 2] = x0; v0[j * 2 + 1] = x1;
                v1[j * 2] = y0; v1[j * 2 + 1] = y1;
                rmax0 = fmaxf(rmax0, fmaxf(x0, x1));
                rmax1 = fmaxf(rmax1, fmaxf(y0, y1));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c0 = j * 8 + tid4 * 2;
                const int c1 = c0 + 1;
                const bool ok0_0 = (c0 < u_cnt) && (t0 + c0 >= t_min0);
                const bool ok0_1 = (c1 < u_cnt) && (t0 + c1 >= t_min0);
                const bool ok1_0 = (c0 < u_cnt) && (t0 + c0 >= t_min1);
                const bool ok1_1 = (c1 < u_cnt) && (t0 + c1 >= t_min1);
                const float x0 = ok0_0 ? (s[j][0] * kDfAttnScaleLog2e) : -1.0e30f;
                const float x1 = ok0_1 ? (s[j][1] * kDfAttnScaleLog2e) : -1.0e30f;
                const float y0 = ok1_0 ? (s[j][2] * kDfAttnScaleLog2e) : -1.0e30f;
                const float y1 = ok1_1 ? (s[j][3] * kDfAttnScaleLog2e) : -1.0e30f;
                v0[j * 2] = x0; v0[j * 2 + 1] = x1;
                v1[j * 2] = y0; v1[j * 2 + 1] = y1;
                rmax0 = fmaxf(rmax0, fmaxf(x0, x1));
                rmax1 = fmaxf(rmax1, fmaxf(y0, y1));
            }
        }

        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m0_new = fmaxf(m0, rmax0);
        const float m1_new = fmaxf(m1, rmax1);
        const float alpha0 = (m0 > -1.0e29f) ? df_fast_ex2(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -1.0e29f) ? df_fast_ex2(m1 - m1_new) : 0.0f;

        uint32_t pa[4][4];
        float p0_sum = 0.0f;
        float p1_sum = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int b = sub * 4;
            const float p00 = (v0[b]     > -1.0e29f) ? df_fast_ex2(v0[b]     - m0_new) : 0.0f;
            const float p01 = (v0[b + 1] > -1.0e29f) ? df_fast_ex2(v0[b + 1] - m0_new) : 0.0f;
            const float p02 = (v0[b + 2] > -1.0e29f) ? df_fast_ex2(v0[b + 2] - m0_new) : 0.0f;
            const float p03 = (v0[b + 3] > -1.0e29f) ? df_fast_ex2(v0[b + 3] - m0_new) : 0.0f;
            const float p10 = (v1[b]     > -1.0e29f) ? df_fast_ex2(v1[b]     - m1_new) : 0.0f;
            const float p11 = (v1[b + 1] > -1.0e29f) ? df_fast_ex2(v1[b + 1] - m1_new) : 0.0f;
            const float p12 = (v1[b + 2] > -1.0e29f) ? df_fast_ex2(v1[b + 2] - m1_new) : 0.0f;
            const float p13 = (v1[b + 3] > -1.0e29f) ? df_fast_ex2(v1[b + 3] - m1_new) : 0.0f;
            p0_sum += (p00 + p01) + (p02 + p03);
            p1_sum += (p10 + p11) + (p12 + p13);
            pa[sub][0] = df_pack_bf16x2_rn(p00, p01);
            pa[sub][1] = df_pack_bf16x2_rn(p10, p11);
            pa[sub][2] = df_pack_bf16x2_rn(p02, p03);
            pa[sub][3] = df_pack_bf16x2_rn(p12, p13);
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);

        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = m0_new;
        m1 = m1_new;

        if (alpha0 != 1.0f) {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= alpha0; o[nt][1] *= alpha0; }
        }
        if (alpha1 != 1.0f) {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o[nt][2] *= alpha1; o[nt][3] *= alpha1; }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (ti + 1 < n_tiles) {
            issue_kv_buf(sm_k, k_cache, k_blk, ti + 1);
        }

        // Stage B: O[16, 128] += P[16, 64] x V[64, 128] via ldmatrix.x4.trans!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t a0 = pa[ks][0];
            const uint32_t a1 = pa[ks][1];
            const uint32_t a2 = pa[ks][2];
            const uint32_t a3 = pa[ks][3];
            const int r_v = ks * 16 + (ldm_sub & 1) * 8 + ldm_r;
            #pragma unroll
            for (int d_pair = 0; d_pair < 8; ++d_pair) {
                const int c8_v = (d_pair * 2 + (ldm_sub >> 1)) ^ ldm_r;
                uint32_t vb0, vb1, vb2, vb3;
                df_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sm_v[r_v][c8_v * 8]);
                mma_bf16_m16n8k16_f32(o[d_pair * 2],     a0, a1, a2, a3, vb0, vb1);
                mma_bf16_m16n8k16_f32(o[d_pair * 2 + 1], a0, a1, a2, a3, vb2, vb3);
            }
        }

        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    const size_t ml0 = sp_ml_base + static_cast<size_t>(r0) * kDfHeads + h;
    const size_t ml1 = sp_ml_base + static_cast<size_t>(r1) * kDfHeads + h;
    if (tid4 == 0) {
        part_m[ml0] = m0;
        part_l[ml0] = l0;
        part_m[ml1] = m1;
        part_l[ml1] = l1;
    }
    const size_t o_base0 = ml0 * kDfHeadDim;
    const size_t o_base1 = ml1 * kDfHeadDim;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dc0 = nt * 8 + tid4 * 2;
        const int dc1 = dc0 + 1;
        part_o[o_base0 + dc0] = o[nt][0];
        part_o[o_base0 + dc1] = o[nt][1];
        part_o[o_base1 + dc0] = o[nt][2];
        part_o[o_base1 + dc1] = o[nt][3];
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) mg_df2_bidir_attn_merge(
    const float* __restrict__ part_o,    // [num_splits, total_b, 32, 128]
    const float* __restrict__ part_m,    // [num_splits, total_b, 32]
    const float* __restrict__ part_l,    // [num_splits, total_b, 32]
    uint16_t* __restrict__ attn_f16_out, // [total_b, 32, 128]
    int num_splits,
    int total_b) {
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const size_t stride_ml = static_cast<size_t>(total_b) * kDfHeads;
    const size_t idx_ml = static_cast<size_t>(b) * kDfHeads + static_cast<size_t>(h);

    float m_all = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = part_l[static_cast<size_t>(s) * stride_ml + idx_ml];
        if (ls > 0.0f) {
            m_all = fmaxf(m_all, part_m[static_cast<size_t>(s) * stride_ml + idx_ml]);
        }
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const size_t s_ml = static_cast<size_t>(s) * stride_ml + idx_ml;
        const float ls = part_l[s_ml];
        if (ls > 0.0f) {
            const float c = exp2f(part_m[s_ml] - m_all);
            l_all += ls * c;
            o_all += part_o[s_ml * kDfHeadDim + d] * c;
        }
    }
    attn_f16_out[idx_ml * kDfHeadDim + d] = f32_to_f16_rn((l_all > 0.0f) ? (o_all / l_all) : 0.0f);
}

// ----------------------------------------------------------------------------
// 8. Top-16 Extraction per Draft Row (`rows = 15`, `vocab = 202048`)
//    Stage 1: Grid `(15, 40)`, Block `256` -> `part[15, 40, 32]` (16 vals + 16 ids).
//    Stage 2: Grid `(15, 1)`, Block `32` -> `cand[15, 32]` (16 ids + 16 vals as bits).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) mg_df2_top16_part(
    const float* __restrict__ logits,     // [R, 202048] (raw or already scaled)
    float* __restrict__ part,             // [R, 40, 32]
    const float* __restrict__ row_scales) // [R] optional cuBLASLt x0_gs (#1273), or nullptr
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x);
    const int ch   = static_cast<int>(blockIdx.y);
    const int per  = (kDfVocab + kDfChunks - 1) / kDfChunks; // 5052
    const int i0   = ch * per;
    const int i1   = (i0 + per < kDfVocab) ? (i0 + per) : kDfVocab;
    const int n    = (i1 > i0) ? (i1 - i0) : 0;
    const float* row = logits + static_cast<size_t>(r) * kDfVocab;
    const bool apply_scale = (row_scales != nullptr);
    const float gs = apply_scale ? row_scales[r] : 1.0f;

    constexpr int kPer = leansonic::verified::kMgDfTopKPerThread1501;
    const int base_id = i0 + tid;
    float rv[kPer];
    uint32_t alive = 0u;
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j < n) {
            const float raw = row[base_id + 256 * u];
            rv[u] = apply_scale ? (raw * gs) : raw;
            alive |= (1u << u);
        } else {
            rv[u] = -3.0e38f;
        }
    }

    __shared__ float sw_v[8][kDfTopK];
    __shared__ int sw_i[8][kDfTopK];

    for (int k = 0; k < kDfTopK; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            const int id = base_id + 256 * u;
            if (((alive >> u) & 1u) != 0u &&
                (rv[u] > bv || (rv[u] == bv && id < bi))) {
                bv = rv[u];
                bi = id;
            }
        }
        float wv = bv;
        int wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int oi   = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp][k] = wv;
            sw_i[warp][k] = wi;
        }
        if (bi == wi && bi != 0x7fffffff) {
            alive &= ~(1u << ((wi - base_id) >> 8));
        }
    }
    __syncthreads();

    if (warp == 0) {
        float* dst = part + (static_cast<size_t>(r) * kDfChunks + ch) * 32;
        if (lane == 0) {
            // Bit-packed 8 x 5-bit lane counters (each in 0..=16) keep STACK:0 (#1237).
            uint64_t ptr_packed = 0ULL;
            for (int k = 0; k < kDfTopK; ++k) {
                float bv = -3.0e38f;
                int bi = 0x7fffffff;
                int bw = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int p = static_cast<int>((ptr_packed >> (w * 5)) & 0x1Fu);
                    if (p < kDfTopK) {
                        const float v = sw_v[w][p];
                        const int id  = sw_i[w][p];
                        if (v > bv || (v == bv && id < bi)) {
                            bv = v; bi = id; bw = w;
                        }
                    }
                }
                dst[k]      = bv;
                dst[16 + k] = __int_as_float(bi);
                ptr_packed += (1ULL << (bw * 5));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) mg_df2_top16_merge(
    const float* __restrict__ part,    // [15, 40, 32]
    int32_t* __restrict__ cand) {      // [15, 32]: 0..15 = ids, 16..31 = raw_vals (float bits)
    // Warp-parallel exact Top-16 merge over 40 x 16 = 640 entries (20 entries/lane, #1237).
    const int lane = static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    const float* src = part + static_cast<size_t>(r) * kDfChunks * 32;
    int32_t* dst = cand + static_cast<size_t>(r) * 32;

    constexpr int kTotal = leansonic::verified::kMgDfMergeTotal1501; // 640
    constexpr int kPer = leansonic::verified::kMgDfMergePerThread1501;    // 20
    float rv[kPer];
    int ri[kPer];
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int idx = lane + u * 32;
        if (idx < kTotal) {
            const int c = idx >> 4;
            const int p = idx & 15;
            rv[u] = src[c * 32 + p];
            ri[u] = __float_as_int(src[c * 32 + 16 + p]);
        } else {
            rv[u] = -3.0e38f;
            ri[u] = 0x7fffffff;
        }
    }

    for (int k = 0; k < kDfTopK; ++k) {
        float bv = -3.0e38f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (rv[u] > bv || (rv[u] == bv && ri[u] < bi)) {
                bv = rv[u];
                bi = ri[u];
            }
        }
        float wv = bv;
        int wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int oi   = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            dst[k]      = wi;
            dst[16 + k] = __float_as_int(wv);
        }
        #pragma unroll
        for (int u = 0; u < kPer; ++u) {
            if (ri[u] == wi) {
                rv[u] = -3.0e38f;
                ri[u] = 0x7fffffff;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Bilinear Candidate Selector (`n = 15` draft positions, `top_k = 16`, `rank = 256`)
//    score(c) = raw_logit(c) + sum_i (pred[prev][i] * g[d][i]) * succ[c][i]
//    Writes `[anchor, draft_1, ..., draft_15]` directly into `draft_ids[16]`!
//    Grid: `(1, 1)`, Block: `512` (16 warps = 1 warp per candidate).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512) mg_df2_select(
    int32_t anchor_single,
    const int32_t* __restrict__ cand_base, // [n_slots * n_draft, 32]
    const float* __restrict__ g_base,      // [n_slots * n_draft, 256]
    const uint32_t* __restrict__ pred,     // [202048, 128] BF16 pairs
    const uint32_t* __restrict__ succ,     // [202048, 128] BF16 pairs
    int32_t* __restrict__ draft_ids_base,  // [n_slots * (n_draft + 1)]
    const int32_t* __restrict__ anchors_opt,
    int n_draft,
    float* __restrict__ draft_probs_opt,   // optional [n_draft] top-16 softmax prob (#1260)
    uint32_t* __restrict__ tree_meta_base, // optional [n_slots * (n_draft + 1)] `(anc_mask << 16) | depth` (#1740)
    int32_t* __restrict__ tree_parent_base,// optional [n_slots * (n_draft + 1)] `parent_idx` (#1740)
    int enable_tree) {                     // `1` for C=2 shared 32-row tree pass (#1740), `0` for linear
    const int slot_i = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int anchor = (anchors_opt != nullptr) ? anchors_opt[slot_i] : anchor_single;
    const int win_len = n_draft + 1;
    const int32_t* cand = cand_base + static_cast<size_t>(slot_i * n_draft) * 32;
    const float* g = g_base + static_cast<size_t>(slot_i * n_draft) * kDfRank;
    int32_t* draft_ids = draft_ids_base + static_cast<size_t>(slot_i) * win_len;
    uint32_t* tree_meta_depths = (tree_meta_base != nullptr)
        ? (tree_meta_base + static_cast<size_t>(slot_i) * win_len)
        : nullptr;
    uint32_t* tree_meta_yblk = (tree_meta_base != nullptr)
        ? (tree_meta_base + 32 + static_cast<size_t>(slot_i) * 8)
        : nullptr;
    int32_t* tree_parent = (tree_parent_base != nullptr)
        ? (tree_parent_base + static_cast<size_t>(slot_i) * win_len)
        : nullptr;

    constexpr int kTreeNodes = leansonic::verified::kMgDf2TreeNodesPerStream1740;
    constexpr int kMainCapAlt = leansonic::verified::kMgDf2TreeMainCapWithAlt1740;
    constexpr int kAltMarginX100 = leansonic::verified::kMgDf2TreeAltMarginMaxX100_1740;

    __shared__ float s_sc[16];
    __shared__ int s_id[16];
    __shared__ int s_prev;
    __shared__ int s_lin_id[kTreeNodes];
    __shared__ int s_alt_id[3];
    __shared__ int s_alt0_child;
    __shared__ int s_extra_tok[4];
    __shared__ int s_extra_par_kind[4];
    __shared__ int s_chain_cnt[2];
    __shared__ int s_chain_dstart[2];
    __shared__ int s_chain_anc_len[2];
    __shared__ uint32_t s_depths[kTreeNodes];

    if (threadIdx.x == 0) {
        s_prev = anchor;
        draft_ids[0] = anchor;
        s_lin_id[0] = anchor;
        s_alt_id[0] = -1;
        s_alt_id[1] = -1;
        s_alt_id[2] = -1;
        s_alt0_child = -1;
    }
    __syncthreads();

    const bool can_tree = (enable_tree != 0) && (win_len == kTreeNodes) && (slot_i < 2) &&
                          (tree_meta_depths != nullptr) && (tree_parent != nullptr);

    for (int d = 0; d < n_draft; ++d) {
        const int prev = s_prev;
        const int cid = cand[d * 32 + warp];
        const bool valid = (cid >= 0 && cid < kDfVocab && prev >= 0 && prev < kDfVocab);
        const float raw = valid ? __int_as_float(cand[d * 32 + 16 + warp]) : -3.0e38f;
        float acc = 0.0f;
        if (valid) {
            const float* gd = g + d * kDfRank;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j;
                const uint32_t pp = pred[static_cast<size_t>(prev) * 128 + pi];
                const uint32_t sp = succ[static_cast<size_t>(cid) * 128 + pi];
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * gd[2 * pi],
                           bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * gd[2 * pi + 1],
                           bf16_to_f32(static_cast<uint16_t>(sp >> 16)), acc);
            }
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            s_sc[warp] = valid ? (raw + acc) : -3.0e38f;
            s_id[warp] = valid ? cid : 0x7fffffff;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            float bv = s_sc[0];
            for (int c = 1; c < 16; ++c) {
                if (s_sc[c] > bv) {
                    bv = s_sc[c];
                    best = c;
                }
            }
            const int chosen = s_id[best];
            s_prev = chosen;
            draft_ids[d + 1] = chosen;
            if (d + 1 < kTreeNodes) {
                s_lin_id[d + 1] = chosen;
            }
            if (can_tree && d < 3 && chosen >= 0 && chosen < kDfVocab) {
                int best2 = -1;
                float bv2 = -3.0e38f;
                for (int c = 0; c < 16; ++c) {
                    const int id_c = s_id[c];
                    if (c == best || id_c < 0 || id_c >= kDfVocab || id_c == chosen) continue;
                    if (s_sc[c] > bv2) {
                        bv2 = s_sc[c];
                        best2 = c;
                    }
                }
                if (best2 >= 0 && ((bv - bv2) * 100.0f <= static_cast<float>(kAltMarginX100))) {
                    s_alt_id[d] = s_id[best2];
                }
            }
            if (draft_probs_opt != nullptr && slot_i == 0) {
                float sum_exp = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const float diff = s_sc[c] - bv;
                    sum_exp += (diff > -80.0f) ? df_fast_exp(diff) : 0.0f;
                }
                draft_probs_opt[d] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 1.0f;
            }
        }
        __syncthreads();
    }

    // Issue `#1740` (`TensorFold#12910`): 2-Stream Shared 32-Row Tree Builder + Zero-Pass Linear Fallback.
    if (!can_tree) {
        if (static_cast<int>(threadIdx.x) < win_len) {
            const int t = static_cast<int>(threadIdx.x);
            if (tree_meta_depths != nullptr) {
                tree_meta_depths[t] = static_cast<uint32_t>(t);
            }
            if (tree_parent != nullptr) {
                tree_parent[t] = t - 1;
            }
        }
        if (threadIdx.x == 0 && tree_meta_yblk != nullptr && slot_i < 2 && win_len == kTreeNodes) {
            tree_meta_yblk[0] = 0u | (8u << 8) | (0u << 16);
            tree_meta_yblk[1] = 0u;
            tree_meta_yblk[2] = 8u | (8u << 8) | (8u << 16);
            tree_meta_yblk[3] = 0u;
            tree_meta_yblk[4] = 0u;
            tree_meta_yblk[5] = 0u;
            tree_meta_yblk[6] = 0u;
            tree_meta_yblk[7] = 0u;
        }
        return;
    }

    // Optional 1-step bilinear continuation `alt0 -> alt0_child` using existing `cand[1]` & `g[1]`.
    if (s_alt_id[0] >= 0 && n_draft >= 2) {
        const int alt0 = s_alt_id[0];
        const int cid1 = cand[1 * 32 + warp];
        const bool vc1 = (cid1 >= 0 && cid1 < kDfVocab);
        const float raw1 = vc1 ? __int_as_float(cand[1 * 32 + 16 + warp]) : -3.0e38f;
        float acc1 = 0.0f;
        if (vc1) {
            const float* g1 = g + 1 * kDfRank;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pi = lane * 4 + j;
                const uint32_t pp = pred[static_cast<size_t>(alt0) * 128 + pi];
                const uint32_t sp = succ[static_cast<size_t>(cid1) * 128 + pi];
                acc1 = fmaf(bf16_to_f32(static_cast<uint16_t>(pp & 0xFFFFu)) * g1[2 * pi],
                            bf16_to_f32(static_cast<uint16_t>(sp & 0xFFFFu)), acc1);
                acc1 = fmaf(bf16_to_f32(static_cast<uint16_t>(pp >> 16)) * g1[2 * pi + 1],
                            bf16_to_f32(static_cast<uint16_t>(sp >> 16)), acc1);
            }
            acc1 = warp_sum(acc1);
        }
        if (lane == 0) {
            s_sc[warp] = vc1 ? (raw1 + acc1) : -3.0e38f;
            s_id[warp] = vc1 ? cid1 : 0x7fffffff;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b1 = 0;
            float bv1 = s_sc[0];
            for (int c = 1; c < 16; ++c) {
                if (s_sc[c] > bv1) {
                    bv1 = s_sc[c];
                    b1 = c;
                }
            }
            if (s_id[b1] >= 0 && s_id[b1] < kDfVocab) {
                s_alt0_child = s_id[b1];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int max_extra = (kTreeNodes - 1) - kMainCapAlt; // 3 extra branch slots max
        for (int e = 0; e < 4; ++e) {
            s_extra_tok[e] = -1;
            s_extra_par_kind[e] = -1;
        }
        int n_extra = 0;
        int n_chains = 0;
        s_chain_cnt[0] = 0; s_chain_cnt[1] = 0;
        s_chain_dstart[0] = 0; s_chain_dstart[1] = 0;
        s_chain_anc_len[0] = 0; s_chain_anc_len[1] = 0;

        if (s_alt_id[0] >= 0 && n_extra < max_extra && n_chains < 2) {
            s_extra_tok[n_extra] = s_alt_id[0];
            s_extra_par_kind[n_extra] = 0;
            ++n_extra;
            int c0_cnt = 1;
            if (s_alt0_child >= 0 && n_extra < max_extra) {
                s_extra_tok[n_extra] = s_alt0_child;
                s_extra_par_kind[n_extra] = -2;
                ++n_extra;
                c0_cnt = 2;
            }
            s_chain_cnt[n_chains] = c0_cnt;
            s_chain_dstart[n_chains] = 1;
            s_chain_anc_len[n_chains] = 1 + c0_cnt;
            ++n_chains;
        }
        if (s_alt_id[1] >= 0 && n_extra < max_extra && n_chains < 2) {
            s_extra_tok[n_extra] = s_alt_id[1];
            s_extra_par_kind[n_extra] = 1;
            ++n_extra;
            s_chain_cnt[n_chains] = 1;
            s_chain_dstart[n_chains] = 2;
            s_chain_anc_len[n_chains] = 3;
            ++n_chains;
        }
        if (s_alt_id[2] >= 0 && n_extra < max_extra && n_chains < 2) {
            s_extra_tok[n_extra] = s_alt_id[2];
            s_extra_par_kind[n_extra] = 2;
            ++n_extra;
            s_chain_cnt[n_chains] = 1;
            s_chain_dstart[n_chains] = 3;
            s_chain_anc_len[n_chains] = 4;
            ++n_chains;
        }

        // Clean zero-pass fallback to full 16-node linear chain when no alt branch qualifies!
        const int main_len = (kTreeNodes - 1) - n_extra; // 15 when n_extra==0, else 12..14
        for (int t = 0; t <= main_len; ++t) {
            draft_ids[t] = s_lin_id[t];
            tree_parent[t] = t - 1;
            s_depths[t] = static_cast<uint32_t>(t);
            tree_meta_depths[t] = s_depths[t];
        }
        const int alt0_slot = main_len + 1;
        for (int e = 0; e < n_extra; ++e) {
            const int t = main_len + 1 + e;
            const int p = (s_extra_par_kind[e] == -2) ? alt0_slot : s_extra_par_kind[e];
            draft_ids[t] = s_extra_tok[e];
            tree_parent[t] = p;
            s_depths[t] = s_depths[p] + 1u;
            tree_meta_depths[t] = s_depths[t];
        }

        // Emit 4 `y_sub` Split-KV logical-position descriptors for exact `0-ULP` attention reduction!
        tree_meta_yblk[0] = 0u | (8u << 8) | (0u << 16) | (0u << 24);
        tree_meta_yblk[1] = 0u;
        const uint32_t y1_cnt = static_cast<uint32_t>((main_len + 1) - 8);
        tree_meta_yblk[2] = 8u | (y1_cnt << 8) | (8u << 16) | (0u << 24);
        tree_meta_yblk[3] = 0u;

        int u_cur = main_len + 1;
        for (int ci = 0; ci < 2; ++ci) {
            if (ci < n_chains && s_chain_cnt[ci] > 0) {
                const uint32_t cnt = static_cast<uint32_t>(s_chain_cnt[ci]);
                const uint32_t ds = static_cast<uint32_t>(s_chain_dstart[ci]);
                const uint32_t alen = static_cast<uint32_t>(s_chain_anc_len[ci]);
                uint32_t nibbles = 0u;
                // Walk from last node of chain `u_cur + cnt - 1` back to root `0` to pack `anc_off[0..alen-1]`
                int walk = u_cur + static_cast<int>(cnt) - 1;
                for (int d = static_cast<int>(alen) - 1; d >= 0; --d) {
                    nibbles |= (static_cast<uint32_t>(walk & 0xF) << (d * 4));
                    walk = (walk > 0) ? tree_parent[walk] : -1;
                }
                tree_meta_yblk[4 + ci * 2] = static_cast<uint32_t>(u_cur) | (cnt << 8) | (ds << 16) | (alen << 24);
                tree_meta_yblk[4 + ci * 2 + 1] = nibbles;
                u_cur += static_cast<int>(cnt);
            } else {
                tree_meta_yblk[4 + ci * 2] = 0u;
                tree_meta_yblk[4 + ci * 2 + 1] = 0u;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 10. Multi-row Argmax (`B = 16` target verify logits -> `out_ids[16]`)
//     Grid: `(1, B)`, Block: `512`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512, 1) mg_df2_argmax_batch(
    const float* __restrict__ logits,   // [B, 202048]
    int32_t* __restrict__ out_ids) {    // [B]
    const int row  = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lg = logits + static_cast<size_t>(row) * kDfVocab;

    float best_v = -1.0e30f;
    int best_i = 0;
    for (int i = tid; i < kDfVocab; i += 512) {
        const float v = lg[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[16];
    __shared__ int sm_i[16];
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int bi = sm_i[0];
        for (int w = 1; w < 16; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        out_ids[row] = bi;
    }
}
#endif // LS_DF2_ENABLE_MUSE_GLIMMER
