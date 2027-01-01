// LeanSonic — Muse-Glimmer 1.5 30B NVFP4 Blackwell (`sm_120a`) Kernels (Clean-Room)
// Governed by `spec/LeanSonic/Proofs/MuseGlimmer.lean`:
//   - 52 dense layers: 39 SWA (window=2048, RoPE theta=500000) + 13 Global NoPE (layer % 4 == 3)
//   - GQA 16:1 (32 Q heads, 2 KV heads, head_dim=128)
//   - ModelOpt NVFP4 (E2M1 packed U8 + F8_E4M3 per-16 block scale + F32 weight_scale_2)
//   - Phase 1.5b: Low-register SM120 native `cvt.rn.f16x2.e2m1x2` + `fma.rn.f16x2`
//     with FP16 activations (`half2` packed), fused Q+K+V+Gate, and `B_tile = 4` prefill GEMM.

#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif
#include "include/leansonic_verified.cuh"

namespace {

__device__ __forceinline__ float mg_fast_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float mg_fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mg_fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mg_fast_rope_freq(int two_i) {
    // 500000^(-two_i / 128) = exp2(-two_i * log2(500000) / 128)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(-static_cast<float>(two_i) * 0.14790287944784511f));
    return y;
}

static constexpr int kMgD         = leansonic::verified::kMgD1501;
static constexpr int kMgInter     = leansonic::verified::kMgInter1501;
static constexpr int kMgHeads     = leansonic::verified::kMgHeads1501;
static constexpr int kMgKvHeads   = leansonic::verified::kMgKvHeads1501;
static constexpr int kMgHeadDim   = leansonic::verified::kMgHeadDim1501;
static constexpr int kMgQDim      = leansonic::verified::kMgQDim1501;
static constexpr int kMgKvDim     = leansonic::verified::kMgKvDim1501;
static constexpr int kMgQkvgTotal = leansonic::verified::kMgQkvgTotal1501; // 8704
static constexpr int kMgVocab     = leansonic::verified::kMgVocab1501;
static constexpr int kMgSwaWindow = leansonic::verified::kMgSwaWindow1501;
static constexpr int kMgSwaRing   = leansonic::verified::kMgSwaRing1501;

static constexpr float kMgEpsNorm     = leansonic::verified::kMgEpsNorm1501;
static constexpr float kMgEpsPostNorm = leansonic::verified::kMgEpsPostNorm1501;
static constexpr float kMgQkScale     = leansonic::verified::kMgQkScale1501;
static constexpr float kMgAttnScale   = leansonic::verified::kMgAttnScale1501; // 1 / sqrt(128)
static constexpr float kMgOutMult     = leansonic::verified::kMgOutMult1501; // 1 / sqrt(26)
static constexpr float kMgSoftcap     = leansonic::verified::kMgSoftcap1501;
static constexpr float kMgRopeTheta   = leansonic::verified::kMgRopeTheta1501;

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

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    return 0;
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b);

__device__ __forceinline__ uint32_t fp8_e4m3_to_f16x2_splat(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    const uint16_t w2 = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    return h01;
#else
    const uint16_t h = f32_to_f16_rn(fp8_e4m3_to_f32(b));
    return static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64_sm120(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr unsigned short kId = leansonic::verified::kMmaZeroScaleIdx1501;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu; // max finite E4M3FN (448.0)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x), "f"(0.0f));
    uint8_t b = static_cast<uint8_t>(out & 0x7Fu);
    return (b == 0x7Fu) ? 0x7Eu : b;
#else
    if (x < (1.0f / 512.0f)) return 0u;
    if (x < (1.0f / 64.0f)) {
        int m = static_cast<int>(rintf(x * 512.0f));
        return static_cast<uint8_t>(m < 0 ? 0 : (m > 7 ? 7 : m));
    }
    uint32_t bits = static_cast<uint32_t>(__float_as_int(x));
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    int man = static_cast<int>((bits >> 20) & 7u);
    if (exp <= 0) return 0u;
    if (exp >= 15) return 0x7Eu;
    return static_cast<uint8_t>((exp << 3) | man);
#endif
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint16_t out;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
        : "=h"(out) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out & 0xFFu);
#else
    auto q = [](float v) -> uint32_t {
        const uint32_t s = (v < 0.0f) ? 8u : 0u;
        const float a = fabsf(v);
        uint32_t m = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u
                   : (a < 1.75f) ? 3u : (a <= 2.5f) ? 4u : (a < 3.5f) ? 5u
                   : (a <= 5.0f) ? 6u : 7u;
        return s | m;
    };
    return static_cast<uint8_t>(q(lo) | (q(hi) << 4));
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

__device__ __forceinline__ float2 fp8_e4m3x2_to_f32x2(uint16_t w2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    return make_float2(
        f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu)),
        f16_to_f32(static_cast<uint16_t>(h01 >> 16)));
#else
    return make_float2(
        fp8_e4m3_to_f32(static_cast<uint8_t>(w2 & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>(w2 >> 8)));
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

// Dot 16 packed NVFP4 weights (uint2) against 16 FP16 activations (two uint4 = 8 half2).
// Uses native SM120 `cvt.rn.f16x2.e2m1x2` + `fma.rn.f16x2` with minimal register pressure.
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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

} // namespace

// ----------------------------------------------------------------------------
// 1. NVFP4 Embedding Lookup + Weightless RMSNorm (`eps = 1e-5`)
//    Grid: `(1, B)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_embed_norm_nvfp4(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const int32_t* __restrict__ step_meta,
    const int32_t* __restrict__ tok_ids_opt,
    float* __restrict__ h_out) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = (tok_ids_opt != nullptr) ? tok_ids_opt[row] : step_meta[0];
    const uint2* row_w = reinterpret_cast<const uint2*>(
        w_u8 + static_cast<size_t>(tok) * (kMgD / 2));
    const uint8_t* row_sc = w_sc + static_cast<size_t>(tok) * (kMgD / 16);
    float* dst = h_out + static_cast<size_t>(row) * kMgD;

    const int nblocks = kMgD / 16;
    float sq = 0.0f;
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
                const float v0 = f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)) * s;
                const float v1 = f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * s;
                dst[base + w * 8 + j * 2]     = v0;
                dst[base + w * 8 + j * 2 + 1] = v1;
                sq = fmaf(v0, v0, sq);
                sq = fmaf(v1, v1, sq);
            }
        }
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
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + kMgEpsNorm);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < kMgD; i += 256) {
        dst[i] *= ir;
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm / CenteredRMSNorm -> FP16 output (`dim = 6656`)
//    Grid: `(1, B)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_rmsnorm_f32(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ w_bf16,
    uint16_t* __restrict__ y_f16_out,
    float eps,
    int centered) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x = x_in + static_cast<size_t>(row) * kMgD;
    uint16_t* y = y_f16_out + static_cast<size_t>(row) * kMgD;

    float sq = 0.0f;
    for (int i = tid; i < kMgD; i += 256) {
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
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + eps);
    }
    __syncthreads();
    const float ir = inv_rms;
    const float bias = centered ? 1.0f : 0.0f;
    for (int i = tid; i < kMgD; i += 256) {
        y[i] = f32_to_f16_rn(x[i] * ir * (bias + bf16_to_f32(w_bf16[i])));
    }
}

// ----------------------------------------------------------------------------
// 3. Fused Post-Norm + Residual Add (`h += CenteredRMSNorm(branch, w, eps)`)
//    Grid: `(1, B)`, Block: `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_post_norm_res_add_f32(
    const float* __restrict__ branch_in,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ residual_io,
    float eps) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* br = branch_in + static_cast<size_t>(row) * kMgD;
    float* res = residual_io + static_cast<size_t>(row) * kMgD;

    float sq = 0.0f;
    for (int i = tid; i < kMgD; i += 256) {
        const float v = br[i];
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
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + eps);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < kMgD; i += 256) {
        res[i] += br[i] * ir * (1.0f + bf16_to_f32(w_bf16[i]));
    }
}

// ----------------------------------------------------------------------------
// 3b. Fused Post-Norm Residual Add + Next Pre-Norm -> FP16 (`B = 1` Solo)
//     1024-thread (`32` warps) `float4`/`uint2` register-only kernel (`0` `sm_buf`,
//     `SHARED = 160 B`, `STACK: 0`, `<= 2` `float4`s/thread) eliminating 104 standalone
//     `mg_rmsnorm_f32` launches + 104 `h_buf` DRAM round-trips per token.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(1024, 1) mg_post_norm_res_add_prenorm_f16(
    const float* __restrict__ branch_in,
    const uint16_t* __restrict__ w_post_bf16,
    float post_eps,
    float* __restrict__ residual_io,
    const uint16_t* __restrict__ w_pre_bf16,
    float pre_eps,
    int pre_centered,
    uint16_t* __restrict__ norm_f16_out) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int n_f4 = leansonic::verified::kMgDNF4_1501; // 1664 = 6656 / 4

    const float4* br4 = reinterpret_cast<const float4*>(branch_in + static_cast<size_t>(row) * kMgD);
    float4* res4 = reinterpret_cast<float4*>(residual_io + static_cast<size_t>(row) * kMgD);
    const uint2* wp4 = reinterpret_cast<const uint2*>(w_post_bf16);
    const uint2* wr4 = reinterpret_cast<const uint2*>(w_pre_bf16);
    uint2* out4 = reinterpret_cast<uint2*>(norm_f16_out + static_cast<size_t>(row) * kMgD);

    __shared__ float sm[32];
    __shared__ float inv_rms;

    const float4 b0 = br4[tid];
    float sq = fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b0.z, b0.z, b0.w * b0.w)));
    const int tid1 = tid + 1024;
    const bool has1 = (tid1 < n_f4);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has1) {
        b1 = br4[tid1];
        sq = fmaf(b1.x, b1.x, fmaf(b1.y, b1.y, fmaf(b1.z, b1.z, fmaf(b1.w, b1.w, sq))));
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float wv = sm[tid];
        wv = warp_sum(wv);
        if (tid == 0) {
            inv_rms = rsqrtf(wv * (1.0f / static_cast<float>(kMgD)) + post_eps);
        }
    }
    __syncthreads();

    const float ir_post = inv_rms;
    float4 r0 = res4[tid];
    {
        const uint2 wp = wp4[tid];
        r0.x += b0.x * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu)));
        r0.y += b0.y * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x >> 16)));
        r0.z += b0.z * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu)));
        r0.w += b0.w * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y >> 16)));
        res4[tid] = r0;
    }
    float sq2 = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)));
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (has1) {
        r1 = res4[tid1];
        const uint2 wp = wp4[tid1];
        r1.x += b1.x * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu)));
        r1.y += b1.y * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x >> 16)));
        r1.z += b1.z * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu)));
        r1.w += b1.w * ir_post * (1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y >> 16)));
        res4[tid1] = r1;
        sq2 = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sq2))));
    }
    sq2 = warp_sum(sq2);
    if ((tid & 31) == 0) sm[tid >> 5] = sq2;
    __syncthreads();
    if (tid < 32) {
        float wv = sm[tid];
        wv = warp_sum(wv);
        if (tid == 0) {
            inv_rms = rsqrtf(wv * (1.0f / static_cast<float>(kMgD)) + pre_eps);
        }
    }
    __syncthreads();

    const float ir_pre = inv_rms;
    const float bias = pre_centered ? 1.0f : 0.0f;
    {
        const uint2 wr = wr4[tid];
        const uint16_t h0 = f32_to_f16_rn(r0.x * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.x & 0xFFFFu))));
        const uint16_t h1 = f32_to_f16_rn(r0.y * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.x >> 16))));
        const uint16_t h2 = f32_to_f16_rn(r0.z * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.y & 0xFFFFu))));
        const uint16_t h3 = f32_to_f16_rn(r0.w * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.y >> 16))));
        out4[tid] = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
    }
    if (has1) {
        const uint2 wr = wr4[tid1];
        const uint16_t h0 = f32_to_f16_rn(r1.x * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.x & 0xFFFFu))));
        const uint16_t h1 = f32_to_f16_rn(r1.y * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.x >> 16))));
        const uint16_t h2 = f32_to_f16_rn(r1.z * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.y & 0xFFFFu))));
        const uint16_t h3 = f32_to_f16_rn(r1.w * ir_pre * (bias + bf16_to_f32(static_cast<uint16_t>(wr.y >> 16))));
        out4[tid1] = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
    }
}

// Exact cuBLASLt 128x4 swizzle indexers (`#1286`, proven bit-exact in
// `LeanSonic.Proofs.MuseGlimmerV381PerfSsot.mg_swiz_u32_and_u16_exact_byte_equiv_1286`).
static __device__ __forceinline__ uint8_t mg_load_sc8(
    const uint8_t* __restrict__ w_sc, int row, int blk, int num_k4, int is_swiz) {
    if (!is_swiz) {
        return w_sc[static_cast<size_t>(row) * static_cast<size_t>(num_k4 << 2) + blk];
    }
    const size_t tile = static_cast<size_t>(row >> 7) * static_cast<size_t>(num_k4) + static_cast<size_t>(blk >> 2);
    const size_t b_off = (tile << 9)
        | (static_cast<size_t>(row & 31) << 4)
        | (static_cast<size_t>((row >> 5) & 3) << 2)
        | static_cast<size_t>(blk & 3);
    return w_sc[b_off];
}

static __device__ __forceinline__ uint16_t mg_load_sc16(
    const uint8_t* __restrict__ w_sc, int row, int blk, int num_k4, int is_swiz) {
    if (!is_swiz) {
        return reinterpret_cast<const uint16_t*>(w_sc)[static_cast<size_t>(row) * static_cast<size_t>(num_k4 << 1) + blk];
    }
    const size_t tile = static_cast<size_t>(row >> 7) * static_cast<size_t>(num_k4) + static_cast<size_t>(blk >> 1);
    const size_t u16_off = (tile << 8)
        | (static_cast<size_t>(row & 31) << 3)
        | (static_cast<size_t>((row >> 5) & 3) << 1)
        | static_cast<size_t>(blk & 1);
    return reinterpret_cast<const uint16_t*>(w_sc)[u16_off];
}

static __device__ __forceinline__ uint32_t mg_load_sc32_swiz(
    const uint8_t* __restrict__ w_sc, int row, int k64, int num_k4) {
    const size_t tile = static_cast<size_t>(row >> 7) * static_cast<size_t>(num_k4) + static_cast<size_t>(k64);
    const size_t u32_off = (tile << 7)
        | (static_cast<size_t>(row & 31) << 2)
        | static_cast<size_t>((row >> 5) & 3);
    return reinterpret_cast<const uint32_t*>(w_sc)[u32_off];
}

// ----------------------------------------------------------------------------
// 4a. Low-Register SM120 NVFP4 W4A16 GEMV (`x_f16` -> `y_f32`, `B = 1`)
//     4 warps/CTA, Block = 128, Grid = `(ceil(M / 4), 1)`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 8) mg_nvfp4_gemv_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_out,
    int M,
    int K,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= M) return;

    const int nblocks32 = K >> 5;
    const int num_k4 = K >> 6;
    const uint4* row_w = reinterpret_cast<const uint4*>(
        w_u8 + static_cast<size_t>(out_row) * static_cast<size_t>(K >> 1));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16); // 8 FP16 per uint4

    float acc = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const uint4 wv = row_w[blk];
        const float2 sc = fp8_e4m3x2_to_f32x2(mg_load_sc16(w_sc, out_row, blk, num_k4, is_swiz));
        const int xb = blk << 2;
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x4[xb],     x4[xb + 1]), sc.x, acc);
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x4[xb + 2], x4[xb + 3]), sc.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y_out[out_row] = acc * sc2;
    }
}

// ----------------------------------------------------------------------------
// 4a-r4. Coalesced 4-Row/Warp (`r0, r0+32, r0+64, r0+96`) Swizzled NVFP4 GEMV (`B = 1`, `0-ULP`)
//        Reuses `x_f16` (`64 B` -> 4x less L1 traffic) and loads all 4 rows' cuBLASLt `128x4`
//        swizzled FP8 scales in ONE 16B `uint4` (`LDG.E.128`) while preserving exact `blk` order.
//        2 warps/CTA, Block = 64, Grid = `(M / 8, 1)` (requires `M % 128 == 0`, `K % 64 == 0`).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64, 8) mg_nvfp4_gemv_r4_swiz_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_out,
    int M,
    int K) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = static_cast<int>(blockIdx.x) * 2 + warp;
    const int tile_m = gid >> 5;
    const int sub = gid & 31;
    const int r0 = (tile_m << 7) | sub;
    if (r0 + 96 >= M) return;

    const int nblocks32 = K >> 5;
    const int num_k4 = K >> 6;
    const size_t row_stride = static_cast<size_t>(K >> 1);
    const uint4* rw0 = reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(r0) * row_stride);
    const uint4* rw1 = reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(r0 + 32) * row_stride);
    const uint4* rw2 = reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(r0 + 64) * row_stride);
    const uint4* rw3 = reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(r0 + 96) * row_stride);
    const uint4* sc4_base = reinterpret_cast<const uint4*>(w_sc);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
    const size_t tile_base = static_cast<size_t>(tile_m) * static_cast<size_t>(num_k4);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const size_t tile = tile_base + static_cast<size_t>(blk >> 1);
        const uint4 sc4 = sc4_base[(tile << 5) | static_cast<size_t>(sub)];
        const int sh = (blk & 1) << 4;
        const int xb = blk << 2;
        const uint4 x0 = x4[xb];
        const uint4 x1 = x4[xb + 1];
        const uint4 x2 = x4[xb + 2];
        const uint4 x3 = x4[xb + 3];
        {
            const uint4 wv = rw0[blk];
            const float2 sc = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>((sc4.x >> sh) & 0xFFFFu));
            acc0 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x0, x1), sc.x, acc0);
            acc0 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x2, x3), sc.y, acc0);
        }
        {
            const uint4 wv = rw1[blk];
            const float2 sc = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>((sc4.y >> sh) & 0xFFFFu));
            acc1 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x0, x1), sc.x, acc1);
            acc1 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x2, x3), sc.y, acc1);
        }
        {
            const uint4 wv = rw2[blk];
            const float2 sc = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>((sc4.z >> sh) & 0xFFFFu));
            acc2 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x0, x1), sc.x, acc2);
            acc2 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x2, x3), sc.y, acc2);
        }
        {
            const uint4 wv = rw3[blk];
            const float2 sc = fp8_e4m3x2_to_f32x2(static_cast<uint16_t>((sc4.w >> sh) & 0xFFFFu));
            acc3 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x0, x1), sc.x, acc3);
            acc3 = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x2, x3), sc.y, acc3);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    acc2 = warp_sum(acc2);
    acc3 = warp_sum(acc3);
    if (lane == 0) {
        y_out[r0]      = acc0 * sc2;
        y_out[r0 + 32] = acc1 * sc2;
        y_out[r0 + 64] = acc2 * sc2;
        y_out[r0 + 96] = acc3 * sc2;
    }
}

// ----------------------------------------------------------------------------
// 4b. Fused Q+K+V+Gate SM120 NVFP4 GEMV (`M_total = 8704`, `K = 6656`, `B = 1`)
//     4 warps/CTA, Block = 128, Grid = `(2176, 1)`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 8) mg_nvfp4_qkvg_gemv_f32(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ wg_u8, const uint8_t* __restrict__ wg_sc, float g_sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ g_out,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = static_cast<int>(blockIdx.x) * 4 + warp;
    if (gid >= kMgQkvgTotal) return;

    const uint8_t* w_base;
    const uint8_t* s_base;
    float sc2;
    float* y_dst;
    int local_row;
    if (gid < kMgQDim) {
        w_base = wq_u8; s_base = wq_sc; sc2 = q_sc2; y_dst = q_out; local_row = gid;
    } else if (gid < kMgQDim + kMgKvDim) {
        w_base = wk_u8; s_base = wk_sc; sc2 = k_sc2; y_dst = k_out; local_row = gid - kMgQDim;
    } else if (gid < kMgQDim + 2 * kMgKvDim) {
        w_base = wv_u8; s_base = wv_sc; sc2 = v_sc2; y_dst = v_out; local_row = gid - (kMgQDim + kMgKvDim);
    } else {
        w_base = wg_u8; s_base = wg_sc; sc2 = g_sc2; y_dst = g_out; local_row = gid - (kMgQDim + 2 * kMgKvDim);
    }

    const int nblocks32 = kMgD >> 5;
    const int num_k4 = kMgD >> 6;
    const uint4* row_w = reinterpret_cast<const uint4*>(
        w_base + static_cast<size_t>(local_row) * (kMgD >> 1));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

    float acc = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const uint4 wv = row_w[blk];
        const float2 sc = fp8_e4m3x2_to_f32x2(mg_load_sc16(s_base, local_row, blk, num_k4, is_swiz));
        const int xb = blk << 2;
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x4[xb],     x4[xb + 1]), sc.x, acc);
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x4[xb + 2], x4[xb + 3]), sc.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y_dst[local_row] = acc * sc2;
    }
}

// ----------------------------------------------------------------------------
// 4c. Low-Register Multi-Row `B_tile = 4` NVFP4 GEMM (`x_f16` -> `y_f32`)
//     Loads each 8B weight block ONCE and reuses across up to 4 tokens!
//     4 warps/CTA, Block = 128, Grid = `(ceil(M / 4), ceil(B / 4))`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) mg_nvfp4_gemm_b8_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= M) return;
    const int b0 = static_cast<int>(blockIdx.y) * 4;
    const int b_cnt = (B - b0 < 4) ? (B - b0) : 4;

    const int nblocks = K >> 4;
    const int num_k4 = K >> 6;
    const uint2* row_w = reinterpret_cast<const uint2*>(
        w_u8 + static_cast<size_t>(out_row) * static_cast<size_t>(K >> 1));
    const int k8 = K >> 3; // uint4 stride per token
    const uint4* x_base = reinterpret_cast<const uint4*>(
        x_f16 + static_cast<size_t>(b0) * static_cast<size_t>(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int blk = lane; blk < nblocks; blk += 32) {
        const uint2 wv = row_w[blk];
        const float s = fp8_e4m3_to_f32(mg_load_sc8(w_sc, out_row, blk, num_k4, is_swiz));
        const int xb = blk << 1;
        a0 = fmaf(dot16_nvfp4_h2_f32(wv, x_base[xb], x_base[xb + 1]), s, a0);
        if (b_cnt > 1) a1 = fmaf(dot16_nvfp4_h2_f32(wv, x_base[k8 + xb], x_base[k8 + xb + 1]), s, a1);
        if (b_cnt > 2) a2 = fmaf(dot16_nvfp4_h2_f32(wv, x_base[2 * k8 + xb], x_base[2 * k8 + xb + 1]), s, a2);
        if (b_cnt > 3) a3 = fmaf(dot16_nvfp4_h2_f32(wv, x_base[3 * k8 + xb], x_base[3 * k8 + xb + 1]), s, a3);
    }
    a0 = warp_sum(a0);
    if (lane == 0) y_out[static_cast<size_t>(b0) * static_cast<size_t>(M) + out_row] = a0 * sc2;
    if (b_cnt > 1) {
        a1 = warp_sum(a1);
        if (lane == 0) y_out[static_cast<size_t>(b0 + 1) * static_cast<size_t>(M) + out_row] = a1 * sc2;
    }
    if (b_cnt > 2) {
        a2 = warp_sum(a2);
        if (lane == 0) y_out[static_cast<size_t>(b0 + 2) * static_cast<size_t>(M) + out_row] = a2 * sc2;
    }
    if (b_cnt > 3) {
        a3 = warp_sum(a3);
        if (lane == 0) y_out[static_cast<size_t>(b0 + 3) * static_cast<size_t>(M) + out_row] = a3 * sc2;
    }
}

// ----------------------------------------------------------------------------
// 5a. Low-Register Fused NVFP4 SwiGLU GEMV (`x_f16` -> `mid_f16`, `B = 1`)
//     4 warps/CTA, Block = 128, Grid = `(ceil(M / 4), 1)`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 8) mg_nvfp4_swiglu_gemv_f32(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint16_t* __restrict__ x_f16,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= M) return;

    const int nblocks32 = K >> 5;
    const int num_k4 = K >> 6;
    const size_t w_off = static_cast<size_t>(out_row) * static_cast<size_t>(K >> 1);
    const uint4* rg_w = reinterpret_cast<const uint4*>(wg_u8 + w_off);
    const uint4* ru_w = reinterpret_cast<const uint4*>(wu_u8 + w_off);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

    float ag = 0.0f;
    float au = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const int xb = blk << 2;
        const uint4 wgv = rg_w[blk];
        const float2 sg = fp8_e4m3x2_to_f32x2(mg_load_sc16(wg_sc, out_row, blk, num_k4, is_swiz));
        const uint4 wuv = ru_w[blk];
        const float2 su = fp8_e4m3x2_to_f32x2(mg_load_sc16(wu_sc, out_row, blk, num_k4, is_swiz));
        {
            const uint4 x0 = x4[xb], x1 = x4[xb + 1];
            ag = fmaf(dot16_nvfp4_h2_f32(make_uint2(wgv.x, wgv.y), x0, x1), sg.x, ag);
            au = fmaf(dot16_nvfp4_h2_f32(make_uint2(wuv.x, wuv.y), x0, x1), su.x, au);
        }
        {
            const uint4 x2 = x4[xb + 2], x3 = x4[xb + 3];
            ag = fmaf(dot16_nvfp4_h2_f32(make_uint2(wgv.z, wgv.w), x2, x3), sg.y, ag);
            au = fmaf(dot16_nvfp4_h2_f32(make_uint2(wuv.z, wuv.w), x2, x3), su.y, au);
        }
    }
    ag = warp_sum(ag) * wg_sc2;
    au = warp_sum(au) * wu_sc2;
    if (lane == 0) {
        const float sig = 1.0f / (1.0f + mg_fast_exp(-ag));
        mid_f16_out[out_row] = f32_to_f16_rn((ag * sig) * au);
    }
}

// ----------------------------------------------------------------------------
// 5b. Low-Register Multi-Row `B_tile = 4` Fused NVFP4 SwiGLU (`x_f16` -> `mid_f16`)
//     4 warps/CTA, Block = 128, Grid = `(ceil(M / 4), ceil(B / 4))`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) mg_nvfp4_swiglu_b8_f32(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint16_t* __restrict__ x_f16,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= M) return;
    const int b0 = static_cast<int>(blockIdx.y) * 4;
    const int b_cnt = (B - b0 < 4) ? (B - b0) : 4;

    const int nblocks = K >> 4;
    const int num_k4 = K >> 6;
    const size_t w_off = static_cast<size_t>(out_row) * static_cast<size_t>(K >> 1);
    const uint2* rg_w = reinterpret_cast<const uint2*>(wg_u8 + w_off);
    const uint2* ru_w = reinterpret_cast<const uint2*>(wu_u8 + w_off);
    const int k8 = K >> 3;
    const uint4* x_base = reinterpret_cast<const uint4*>(
        x_f16 + static_cast<size_t>(b0) * static_cast<size_t>(K));

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (int blk = lane; blk < nblocks; blk += 32) {
        const uint2 wgv = rg_w[blk];
        const float sg = fp8_e4m3_to_f32(mg_load_sc8(wg_sc, out_row, blk, num_k4, is_swiz));
        const uint2 wuv = ru_w[blk];
        const float su = fp8_e4m3_to_f32(mg_load_sc8(wu_sc, out_row, blk, num_k4, is_swiz));
        const int xb = blk << 1;
        {
            const uint4 x0 = x_base[xb], x1 = x_base[xb + 1];
            g0 = fmaf(dot16_nvfp4_h2_f32(wgv, x0, x1), sg, g0);
            u0 = fmaf(dot16_nvfp4_h2_f32(wuv, x0, x1), su, u0);
        }
        if (b_cnt > 1) {
            const uint4 x0 = x_base[k8 + xb], x1 = x_base[k8 + xb + 1];
            g1 = fmaf(dot16_nvfp4_h2_f32(wgv, x0, x1), sg, g1);
            u1 = fmaf(dot16_nvfp4_h2_f32(wuv, x0, x1), su, u1);
        }
        if (b_cnt > 2) {
            const uint4 x0 = x_base[2 * k8 + xb], x1 = x_base[2 * k8 + xb + 1];
            g2 = fmaf(dot16_nvfp4_h2_f32(wgv, x0, x1), sg, g2);
            u2 = fmaf(dot16_nvfp4_h2_f32(wuv, x0, x1), su, u2);
        }
        if (b_cnt > 3) {
            const uint4 x0 = x_base[3 * k8 + xb], x1 = x_base[3 * k8 + xb + 1];
            g3 = fmaf(dot16_nvfp4_h2_f32(wgv, x0, x1), sg, g3);
            u3 = fmaf(dot16_nvfp4_h2_f32(wuv, x0, x1), su, u3);
        }
    }
    auto store = [&](int t, float gv, float uv) {
        const float g = warp_sum(gv) * wg_sc2;
        const float u = warp_sum(uv) * wu_sc2;
        if (lane == 0) {
            const float sig = 1.0f / (1.0f + mg_fast_exp(-g));
            mid_f16_out[static_cast<size_t>(b0 + t) * static_cast<size_t>(M) + out_row] =
                f32_to_f16_rn((g * sig) * u);
        }
    };
    store(0, g0, u0);
    if (b_cnt > 1) store(1, g1, u1);
    if (b_cnt > 2) store(2, g2, u2);
    if (b_cnt > 3) store(3, g3, u3);
}

// ----------------------------------------------------------------------------
// 6. QK-RMSNorm (`q *= 3.87`) + Optional RoPE (`theta=500000`) + BF16 KV Write
//    Grid: `(34, B)`, Block: `64`.
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_qk_norm_rope_kv_write(
    float* q_io,
    const float* k_in,
    const float* v_in,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap,
    const float* __restrict__ in_gs,
    int row_stride,
    float q_s2,
    float k_s2,
    float v_s2) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int i   = static_cast<int>(threadIdx.x);
    const int pos = (pos_base >= 0) ? (pos_base + b) : (step_meta[1] + b);
    const float gs = (in_gs != nullptr) ? in_gs[b] : 1.0f;
    const size_t q_step  = (row_stride > 0) ? static_cast<size_t>(row_stride) : static_cast<size_t>(kMgQDim);
    const size_t kv_step = (row_stride > 0) ? static_cast<size_t>(row_stride) : static_cast<size_t>(kMgKvDim);

    float cos_v = 1.0f;
    float sin_v = 0.0f;
    if (is_sliding) {
        const float freq = mg_fast_rope_freq(2 * i);
        const float ang = static_cast<float>(pos) * freq;
        __sincosf(ang, &sin_v, &cos_v);
    }

    __shared__ float sm[2];
    if (blk < kMgHeads) {
        float* qh = q_io + static_cast<size_t>(b) * q_step + static_cast<size_t>(blk) * kMgHeadDim;
        const float q_sc = gs * q_s2;
        const float x0 = qh[i] * q_sc;
        const float x1 = qh[i + 64] * q_sc;
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kMgHeadDim)) + kMgEpsNorm) * kMgQkScale;
        const float q0 = x0 * inv_rms;
        const float q1 = x1 * inv_rms;
        if (is_sliding) {
            qh[i]      = q0 * cos_v - q1 * sin_v;
            qh[i + 64] = q1 * cos_v + q0 * sin_v;
        } else {
            qh[i]      = q0;
            qh[i + 64] = q1;
        }
    } else {
        const int kv_h = blk - kMgHeads;
        const float* kh = k_in + static_cast<size_t>(b) * kv_step + static_cast<size_t>(kv_h) * kMgHeadDim;
        const float* vh = v_in + static_cast<size_t>(b) * kv_step + static_cast<size_t>(kv_h) * kMgHeadDim;
        const float k_sc = gs * k_s2;
        const float v_sc = gs * v_s2;
        const float x0 = kh[i] * k_sc;
        const float x1 = kh[i + 64] * k_sc;
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kMgHeadDim)) + kMgEpsNorm);
        const float k0 = x0 * inv_rms;
        const float k1 = x1 * inv_rms;
        const float kr0 = is_sliding ? (k0 * cos_v - k1 * sin_v) : k0;
        const float kr1 = is_sliding ? (k1 * cos_v + k0 * sin_v) : k1;

        const int slot = is_sliding ? (pos % cache_cap) : pos;
        const size_t coff = (static_cast<size_t>(slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim;
        k_cache[coff + i]      = f32_to_bf16_rn(kr0);
        k_cache[coff + i + 64] = f32_to_bf16_rn(kr1);
        v_cache[coff + i]      = f32_to_bf16_rn(vh[i] * v_sc);
        v_cache[coff + i + 64] = f32_to_bf16_rn(vh[i + 64] * v_sc);
    }
}

// ----------------------------------------------------------------------------
// 7. Causal GQA Attention + Sigmoid Output Gate -> FP16 output
//    Grid: `(32, B)`, Block: `128`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) mg_gqa_attn_gate_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ attn_f16_out,
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap) {
    const int h    = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_h = h >> 4;
    const int pos  = (pos_base >= 0) ? (pos_base + b) : (step_meta[1] + b);

    const int t_start = (is_sliding && (pos + 1 > kMgSwaWindow)) ? (pos + 1 - kMgSwaWindow) : 0;
    const int t_end   = pos + 1;

    const float* qh = q_in + (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    float m = -1.0e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp; t < t_end; t += 4) {
        const int slot = is_sliding ? (t % cache_cap) : t;
        const size_t off = (static_cast<size_t>(slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim;
        float dot = 0.0f;
        dot = fmaf(q0, bf16_to_f32(k_cache[off + lane]),      dot);
        dot = fmaf(q1, bf16_to_f32(k_cache[off + lane + 32]), dot);
        dot = fmaf(q2, bf16_to_f32(k_cache[off + lane + 64]), dot);
        dot = fmaf(q3, bf16_to_f32(k_cache[off + lane + 96]), dot);
        const float score = warp_sum(dot) * kMgAttnScale;

        const float m_new = fmaxf(m, score);
        const float alpha = mg_fast_exp(m - m_new);
        const float beta  = mg_fast_exp(score - m_new);
        l  = l * alpha + beta;
        o0 = o0 * alpha + beta * bf16_to_f32(v_cache[off + lane]);
        o1 = o1 * alpha + beta * bf16_to_f32(v_cache[off + lane + 32]);
        o2 = o2 * alpha + beta * bf16_to_f32(v_cache[off + lane + 64]);
        o3 = o3 * alpha + beta * bf16_to_f32(v_cache[off + lane + 96]);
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
            const float c = mg_fast_exp(sm_m[w] - m_all);
            l_all += sm_l[w] * c;
            o_all += sm_o[w][tid] * c;
        }
    }
    const size_t out_off = (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim + tid;
    const float g = gate_in[out_off];
    const float sig = 1.0f / (1.0f + mg_fast_exp(-g));
    attn_f16_out[out_off] = f32_to_f16_rn((o_all / l_all) * sig);
}

// ----------------------------------------------------------------------------
// 7b. GQA-16 KV-Shared SMEM-Tiled FlashAttention + Sigmoid Gate (`B >= 4`)
//     - Grid = `(4, B)`, Block = `256` (8 warps = 8 Q heads sharing 1 KV head!)
//     - Cuts global KV reads by 8x with 100% coalesced `LDG.E.128` into 8 KiB SMEM
//       (`TK = 16` BF16 KV tiles), zero cross-warp reduction, `LDS.64` broadcast!
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) mg_gqa_attn_gate_gqa16(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ attn_f16_out,
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap) {
    const int grp_idx = static_cast<int>(blockIdx.x); // 0..3
    const int b       = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;                     // 0..7 -> 8 Q heads
    const int lane    = tid & 31;                     // 0..31 -> 4 contiguous dims

    const int kv_h = grp_idx >> 1;                    // 0 or 1
    const int h    = grp_idx * 8 + warp;              // 0..31
    const int pos  = (pos_base >= 0) ? (pos_base + b) : (step_meta[1] + b);

    const int t_start = (is_sliding && (pos + 1 > kMgSwaWindow)) ? (pos + 1 - kMgSwaWindow) : 0;
    const int t_end   = pos + 1;

    const size_t q_base = (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim;
    const float4 qv = reinterpret_cast<const float4*>(q_in + q_base)[lane];

    __shared__ uint16_t sm_k[16][128];
    __shared__ uint16_t sm_v[16][128];

    const int ld_t = tid >> 4; // 0..15 (token in KV tile)
    const int ld_c = tid & 15; // 0..15 (8 BF16 = 16B per thread -> 128 BF16/row)

    float m = -1.0e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma unroll 1
    for (int t0 = t_start; t0 < t_end; t0 += 16) {
        const int u_cnt = (t_end - t0 < 16) ? (t_end - t0) : 16;
        if (ld_t < u_cnt) {
            const int t_abs = t0 + ld_t;
            const int slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            const size_t kv_off = (static_cast<size_t>(slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim + static_cast<size_t>(ld_c) * 8;
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c * 8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c * 8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < u_cnt; ++u) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sm_k[u][lane * 4]);
            const float k0 = __uint_as_float(kv.x << 16);
            const float k1 = __uint_as_float(kv.x & 0xFFFF0000u);
            const float k2 = __uint_as_float(kv.y << 16);
            const float k3 = __uint_as_float(kv.y & 0xFFFF0000u);

            float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
            const float score = warp_sum(dot) * kMgAttnScale;

            const float m_new = fmaxf(m, score);
            const float alpha = mg_fast_exp(m - m_new);
            const float beta  = mg_fast_exp(score - m_new);
            l = l * alpha + beta;

            const uint2 vv = *reinterpret_cast<const uint2*>(&sm_v[u][lane * 4]);
            const float v0 = __uint_as_float(vv.x << 16);
            const float v1 = __uint_as_float(vv.x & 0xFFFF0000u);
            const float v2 = __uint_as_float(vv.y << 16);
            const float v3 = __uint_as_float(vv.y & 0xFFFF0000u);

            o0 = fmaf(o0, alpha, beta * v0);
            o1 = fmaf(o1, alpha, beta * v1);
            o2 = fmaf(o2, alpha, beta * v2);
            o3 = fmaf(o3, alpha, beta * v3);
            m  = m_new;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l;
    const float4 gv = reinterpret_cast<const float4*>(gate_in + q_base)[lane];
    const float s0 = 1.0f / (1.0f + mg_fast_exp(-gv.x));
    const float s1 = 1.0f / (1.0f + mg_fast_exp(-gv.y));
    const float s2 = 1.0f / (1.0f + mg_fast_exp(-gv.z));
    const float s3 = 1.0f / (1.0f + mg_fast_exp(-gv.w));

    const uint32_t h01 = static_cast<uint32_t>(f32_to_f16_rn(o0 * inv_l * s0))
                       | (static_cast<uint32_t>(f32_to_f16_rn(o1 * inv_l * s1)) << 16);
    const uint32_t h23 = static_cast<uint32_t>(f32_to_f16_rn(o2 * inv_l * s2))
                       | (static_cast<uint32_t>(f32_to_f16_rn(o3 * inv_l * s3)) << 16);
    reinterpret_cast<uint2*>(attn_f16_out + q_base)[lane] = make_uint2(h01, h23);
}

// ----------------------------------------------------------------------------
// 7c. Blackwell Tensor Core FlashAttention-2 (`mma.m16n8k16` BF16) + Sigmoid Gate
//     - Grid = `(32, ceil(B / 16))`, Block = `128` (4 warps split D=128 into 4x32)
//     - 16x KV token reuse + Tensor Core QK^T & PV -> 4-10x faster at 16K/64K!
//     - 17 KiB SMEM, ~48 regs, 0 spills, exact causal + SWA window masking.
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void mma_bf16_m16n8k16_f32_mg(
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

extern "C" __global__ void __launch_bounds__(128, 4) mg_gqa_flash_attn_tc(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ attn_f16_out,
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap,
    int B) {
    const int h    = static_cast<int>(blockIdx.x); // 0..31
    const int b0   = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;                     // 0..3 (each owns 32 dims of D=128)
    const int lane = tid & 31;
    const int grp  = lane >> 2;                    // 0..7
    const int tid4 = lane & 3;                     // 0..3
    const int kv_h = h >> 4;                       // 0 or 1

    const int p_base = (pos_base >= 0) ? pos_base : step_meta[1];
    const int q_pos_first = p_base + b0;
    const int q_pos_last  = p_base + b0 + b_cnt - 1;
    const int t_start = (is_sliding && (q_pos_first + 1 > kMgSwaWindow))
        ? (q_pos_first + 1 - kMgSwaWindow) : 0;
    const int t_end = q_pos_last + 1;

    // 17 KiB SMEM (bank-conflict-free +8 BF16 padding on Q, K, and V; P stays in registers, #1239):
    __shared__ uint16_t sm_q[16][136];
    __shared__ uint16_t sm_k[16][136];
    __shared__ uint16_t sm_v[16][136]; // +8 padding for bank-conflict-free col reads
    __shared__ float    sm_s[4][16][16];

    // Load Q[b0..b0+15, h, 0..127] F32 -> BF16 into sm_q (128 threads: 16 rows x 8 groups of 16)
    const int q_r = tid >> 3; // 0..15
    const int q_c = (tid & 7) * 16;
    if (q_r < b_cnt) {
        const float* qrow = q_in + (static_cast<size_t>(b0 + q_r) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim + q_c;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            sm_q[q_r][q_c + j] = f32_to_bf16_rn(qrow[j]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) sm_q[q_r][q_c + j] = 0u;
    }
    __syncthreads();

    // Online softmax state for rows `r0 = grp` and `r1 = grp + 8`
    const int r0 = grp;
    const int r1 = grp + 8;
    const int q_pos0 = p_base + b0 + r0;
    const int q_pos1 = p_base + b0 + r1;
    const int t_min0 = (is_sliding && (q_pos0 + 1 > kMgSwaWindow)) ? (q_pos0 + 1 - kMgSwaWindow) : 0;
    const int t_min1 = (is_sliding && (q_pos1 + 1 > kMgSwaWindow)) ? (q_pos1 + 1 - kMgSwaWindow) : 0;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    // Output accumulators for this warp's 32 dims (4 x n8 tiles)
    float o[4][4] = {{0.f}};

    // 128 threads load 16 rows x 128 BF16 (4096 B) = 2 x uint4 (32B) per thread
    const int ld_t = tid >> 3;        // 0..15
    const int ld_c = (tid & 7) * 16;  // 0, 16, ..., 112

    const int d_base = warp * 32;

    #pragma unroll 1
    for (int t0 = t_start; t0 < t_end; t0 += 16) {
        const int u_cnt = (t_end - t0 < 16) ? (t_end - t0) : 16;
        if (ld_t < u_cnt) {
            const int t_abs = t0 + ld_t;
            const int slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            const size_t kv_off = (static_cast<size_t>(slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim + ld_c;
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c])     = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off + 8);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c])     = *reinterpret_cast<const uint4*>(v_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off + 8);
        } else {
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c])     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Stage A: Q[16, d_base..+31] x K[16, d_base..+31]^T -> partial S[16, 16]
        float s0[4] = {0.f, 0.f, 0.f, 0.f}; // cols 0..7
        float s1[4] = {0.f, 0.f, 0.f, 0.f}; // cols 8..15
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kc = d_base + sub * 16 + tid4 * 2;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[r0][kc + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[r1][kc + 8]);

            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm_k[grp][kc]);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm_k[grp][kc + 8]);
            mma_bf16_m16n8k16_f32_mg(s0, a0, a1, a2, a3, b0_0, b0_1);

            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_k[grp + 8][kc]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_k[grp + 8][kc + 8]);
            mma_bf16_m16n8k16_f32_mg(s1, a0, a1, a2, a3, b1_0, b1_1);
        }
        sm_s[warp][r0][tid4 * 2]     = s0[0];
        sm_s[warp][r0][tid4 * 2 + 1] = s0[1];
        sm_s[warp][r1][tid4 * 2]     = s0[2];
        sm_s[warp][r1][tid4 * 2 + 1] = s0[3];
        sm_s[warp][r0][8 + tid4 * 2]     = s1[0];
        sm_s[warp][r0][8 + tid4 * 2 + 1] = s1[1];
        sm_s[warp][r1][8 + tid4 * 2]     = s1[2];
        sm_s[warp][r1][8 + tid4 * 2 + 1] = s1[3];
        __syncthreads();

        // Reduce 4 partial S across warps + causal/SWA mask + online softmax
        // Each lane holds 4 scores for r0 (`c0..c3`) and 4 scores for r1 (`c0..c3`):
        // cols = tid4*2, tid4*2+1, 8+tid4*2, 8+tid4*2+1
        const int c[4] = {tid4 * 2, tid4 * 2 + 1, 8 + tid4 * 2, 8 + tid4 * 2 + 1};
        float v0[4], v1[4];
        float rmax0 = -1.0e30f, rmax1 = -1.0e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cj = c[j];
            const int t_abs = t0 + cj;
            const float sum0 = (sm_s[0][r0][cj] + sm_s[1][r0][cj] + sm_s[2][r0][cj] + sm_s[3][r0][cj]) * kMgAttnScale;
            const float sum1 = (sm_s[0][r1][cj] + sm_s[1][r1][cj] + sm_s[2][r1][cj] + sm_s[3][r1][cj]) * kMgAttnScale;
            v0[j] = (r0 < b_cnt && cj < u_cnt && t_abs >= t_min0 && t_abs <= q_pos0) ? sum0 : -1.0e30f;
            v1[j] = (r1 < b_cnt && cj < u_cnt && t_abs >= t_min1 && t_abs <= q_pos1) ? sum1 : -1.0e30f;
            rmax0 = fmaxf(rmax0, v0[j]);
            rmax1 = fmaxf(rmax1, v1[j]);
        }
        // Reduce across the 4 threads in the same `grp` (`xor 1`, `xor 2`)
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m0_new = fmaxf(m0, rmax0);
        const float m1_new = fmaxf(m1, rmax1);
        const float alpha0 = (m0 > -1.0e29f) ? mg_fast_exp(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -1.0e29f) ? mg_fast_exp(m1 - m1_new) : 0.0f;

        float p0_sum = 0.0f, p1_sum = 0.0f;
        float p0[4], p1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j] = (v0[j] > -1.0e29f) ? mg_fast_exp(v0[j] - m0_new) : 0.0f;
            p1[j] = (v1[j] > -1.0e29f) ? mg_fast_exp(v1[j] - m1_new) : 0.0f;
            p0_sum += p0[j];
            p1_sum += p1[j];
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);

        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = m0_new;
        m1 = m1_new;

        // Rescale O accumulators
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alpha0;
            o[nt][1] *= alpha0;
            o[nt][2] *= alpha1;
            o[nt][3] *= alpha1;
        }

        // All 4 warps compute identical `p0[0..3]` and `p1[0..3]`; pack directly from registers
        // without round-tripping through `sm_p` or taking a CTA barrier (#1239).
        const uint32_t pa0 = static_cast<uint32_t>(f32_to_bf16_rn(p0[0]))
                           | (static_cast<uint32_t>(f32_to_bf16_rn(p0[1])) << 16);
        const uint32_t pa1 = static_cast<uint32_t>(f32_to_bf16_rn(p1[0]))
                           | (static_cast<uint32_t>(f32_to_bf16_rn(p1[1])) << 16);
        const uint32_t pa2 = static_cast<uint32_t>(f32_to_bf16_rn(p0[2]))
                           | (static_cast<uint32_t>(f32_to_bf16_rn(p0[3])) << 16);
        const uint32_t pa3 = static_cast<uint32_t>(f32_to_bf16_rn(p1[2]))
                           | (static_cast<uint32_t>(f32_to_bf16_rn(p1[3])) << 16);

        // Stage B: O[16, d_base..+31] += P[16, 16] x V[16, d_base..+31]

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d_col = d_base + nt * 8 + grp;
            const uint32_t vb0 = static_cast<uint32_t>(sm_v[tid4 * 2][d_col])
                               | (static_cast<uint32_t>(sm_v[tid4 * 2 + 1][d_col]) << 16);
            const uint32_t vb1 = static_cast<uint32_t>(sm_v[8 + tid4 * 2][d_col])
                               | (static_cast<uint32_t>(sm_v[8 + tid4 * 2 + 1][d_col]) << 16);
            mma_bf16_m16n8k16_f32_mg(o[nt], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    // Epilogue: normalize by 1/l, multiply by sigmoid(gate), write FP16
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc0 = d_base + nt * 8 + tid4 * 2;
        const int dc1 = dc0 + 1;
        if (r0 < b_cnt) {
            const size_t base0 = (static_cast<size_t>(b0 + r0) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim;
            const float g0 = gate_in[base0 + dc0];
            const float g1 = gate_in[base0 + dc1];
            attn_f16_out[base0 + dc0] = f32_to_f16_rn((o[nt][0] * inv_l0) / (1.0f + mg_fast_exp(-g0)));
            attn_f16_out[base0 + dc1] = f32_to_f16_rn((o[nt][1] * inv_l0) / (1.0f + mg_fast_exp(-g1)));
        }
        if (r1 < b_cnt) {
            const size_t base1 = (static_cast<size_t>(b0 + r1) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim;
            const float g0 = gate_in[base1 + dc0];
            const float g1 = gate_in[base1 + dc1];
            attn_f16_out[base1 + dc0] = f32_to_f16_rn((o[nt][2] * inv_l1) / (1.0f + mg_fast_exp(-g0)));
            attn_f16_out[base1 + dc1] = f32_to_f16_rn((o[nt][3] * inv_l1) / (1.0f + mg_fast_exp(-g1)));
        }
    }
}

static __device__ __forceinline__ void cp_async_cg_16b_zfill_fa(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

// ----------------------------------------------------------------------------
// 7d. GQA-16 64x-Reuse 2-Stage `cp.async.cg` Double-Buffered FlashAttention-2
static __device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

static __device__ __forceinline__ void ldmatrix_x4_mg(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

static __device__ __forceinline__ void ldmatrix_x4_trans_mg(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr) : "memory");
}

// ----------------------------------------------------------------------------
// 7d. GQA-16 Tensor Core FlashAttention-2 Prefill (`BQ=4, BK=64, 2 CTAs/SM, ldmatrix.x4.trans`)
//     - Grid = `(2 kv_heads, ceil(B / 4))`, Block = `128` (4 warps = 4 tokens, 2 CTAs/SM!)
//     - Cuts `64K` prefill attention latency by -28.0% on PRO 5000 / -24.2% on PRO 4500 (#1241)
//       via two independent cp.async/barrier CTA pipelines per SM + inline `ex2.approx.ftz.f32`.
//     - Q lives in registers (`32 u32/thread`), P packed in registers (`cvt.rn.bf16x2.f32`)
//     - K/V ping-pong overlapped `cp.async.cg` into 32 KiB XOR-swizzled SMEM (0-way bank conflicts)
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 2) mg_gqa16_flash_attn_prefill_tc(
    const float* q_in,
    const float* gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ attn_f16_out,
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap,
    int B,
    const float* __restrict__ gate_gs,
    int qg_stride,
    float gate_s2) {
    const int kv_h  = static_cast<int>(blockIdx.x); // 0 or 1
    const int b0    = static_cast<int>(blockIdx.y) * 4;
    const int b_cnt = (B - b0 < 4) ? (B - b0) : 4;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;                     // 0..3 -> 4 tokens
    const int lane  = tid & 31;
    const int grp   = lane >> 2;                    // 0..7 (Q head 0..7 and 8..15)
    const int tid4  = lane & 3;                     // 0..3

    const int p_base      = (pos_base >= 0) ? pos_base : step_meta[1];
    const int q_pos_first = p_base + b0;
    const int q_pos_last  = p_base + b0 + b_cnt - 1;
    const int t_start     = (is_sliding && (q_pos_first + 1 > kMgSwaWindow))
        ? (q_pos_first + 1 - kMgSwaWindow) : 0;
    const int t_end       = q_pos_last + 1;

    const bool valid_tok = (warp < b_cnt);
    const int  q_pos     = p_base + b0 + warp;
    const int  t_min     = (is_sliding && (q_pos + 1 > kMgSwaWindow)) ? (q_pos + 1 - kMgSwaWindow) : 0;
    const int  h_base    = kv_h * 16;

    constexpr float kMgAttnScaleLog2e = leansonic::verified::kMgAttnScaleLog2e1501;
    const size_t qg_step = (qg_stride > 0) ? static_cast<size_t>(qg_stride) : static_cast<size_t>(kMgQDim);

    // 32 KiB XOR-swizzled SMEM (0 padding, 0-way bank conflicts for cp.async + ldmatrix.x4 + ldmatrix.x4.trans!)
    __shared__ uint16_t sm_k[64][128];
    __shared__ uint16_t sm_v[64][128];

    // Load Q[16, 128] directly into registers (`32 u32/thread` -> ZERO sm_q!)
    uint32_t q_reg[8][4];
    if (valid_tok) {
        const float* q0 = q_in + static_cast<size_t>(b0 + warp) * qg_step + static_cast<size_t>(h_base + grp) * kMgHeadDim;
        const float* q1 = q_in + static_cast<size_t>(b0 + warp) * qg_step + static_cast<size_t>(h_base + grp + 8) * kMgHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kc = ks * 16 + tid4 * 2;
            const float2 f0 = *reinterpret_cast<const float2*>(q0 + kc);
            const float2 f1 = *reinterpret_cast<const float2*>(q1 + kc);
            const float2 f2 = *reinterpret_cast<const float2*>(q0 + kc + 8);
            const float2 f3 = *reinterpret_cast<const float2*>(q1 + kc + 8);
            q_reg[ks][0] = pack_bf16x2_rn(f0.x, f0.y);
            q_reg[ks][1] = pack_bf16x2_rn(f1.x, f1.y);
            q_reg[ks][2] = pack_bf16x2_rn(f2.x, f2.y);
            q_reg[ks][3] = pack_bf16x2_rn(f3.x, f3.y);
        }
    }

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f;
    }

    // 128 threads load 64 rows x 128 BF16 (16,384 B) = 8 x 16B per thread (XOR-swizzled by row & 7)
    const int ld_r0 = tid >> 4;       // 0..7
    const int ld_c8 = tid & 15;       // 0..15 (16B chunk = 8 BF16)
    const int ld_c  = ld_c8 * 8;
    const int n_tiles = (t_end - t_start + 63) >> 6;

    // Precompute shared K/V ring offsets once per tile (`#1311`: eliminates duplicate `t_abs % cache_cap` for V).
    const uint32_t kv_h_off = static_cast<uint32_t>(kv_h * kMgHeadDim + ld_c);
    uint32_t kv_off_cur[8];
    uint32_t kv_ok_mask = 0u;
    auto prepare_kv_tile = [&](int tile_idx) {
        const int t0 = t_start + tile_idx * 64;
        uint32_t mask = 0u;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = ld_r0 + step * 8;
            const bool ok = (t0 + r) < t_end;
            const int t_abs = ok ? (t0 + r) : 0;
            const int slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            kv_off_cur[step] = static_cast<uint32_t>(slot) * (kMgKvHeads * kMgHeadDim) + kv_h_off;
            if (ok) mask |= (1u << step);
        }
        kv_ok_mask = mask;
    };
    auto issue_kv_buf = [&](uint16_t (&sm)[64][128], const uint16_t* cache) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = ld_r0 + step * 8;
            const bool ok = ((kv_ok_mask >> step) & 1u) != 0u;
            const int sc8 = ld_c8 ^ (r & 7);
            cp_async_cg_16b_zfill_fa(&sm[r][sc8 * 8], cache + kv_off_cur[step], ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Precompute lane-invariant ldmatrix offsets
    const int ldm_r   = lane & 7;
    const int ldm_sub = lane >> 3; // 0..3

    if (n_tiles > 0) {
        prepare_kv_tile(0);
        issue_kv_buf(sm_k, k_cache);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        // Overlap V[ti] load with QK[ti] compute + softmax, reusing K[ti] ring offsets!
        issue_kv_buf(sm_v, v_cache);

        const int t0 = t_start + ti * 64;
        const int u_cnt = (t_end - t0 < 64) ? (t_end - t0) : 64;
        const bool tok_active = valid_tok && (t0 <= q_pos) && (t0 + u_cnt - 1 >= t_min);

        uint32_t pa[4][4];
        if (tok_active) {
            // Stage A: S[16 Q heads, 64 KV] = Q[16, 128] x K[64, 128]^T (64 MMAs)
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
                    ldmatrix_x4_mg(kb0, kb1, kb2, kb3, &sm_k[r][c8_k * 8]);
                    mma_bf16_m16n8k16_f32_mg(s[pair * 2],     a0, a1, a2, a3, kb0, kb1);
                    mma_bf16_m16n8k16_f32_mg(s[pair * 2 + 1], a0, a1, a2, a3, kb2, kb3);
                }
            }

            // Online Softmax over all 64 KV tokens (4x fewer O rescalings!)
            const bool full_valid = (u_cnt == 64) && (t0 >= t_min) && (t0 + 63 <= q_pos);
            float v0[16], v1[16];
            float rmax0 = -1.0e30f;
            float rmax1 = -1.0e30f;

            if (full_valid) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x0 = s[j][0] * kMgAttnScaleLog2e;
                    const float x1 = s[j][1] * kMgAttnScaleLog2e;
                    const float y0 = s[j][2] * kMgAttnScaleLog2e;
                    const float y1 = s[j][3] * kMgAttnScaleLog2e;
                    v0[j * 2]     = x0;
                    v0[j * 2 + 1] = x1;
                    v1[j * 2]     = y0;
                    v1[j * 2 + 1] = y1;
                    rmax0 = fmaxf(rmax0, fmaxf(x0, x1));
                    rmax1 = fmaxf(rmax1, fmaxf(y0, y1));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = j * 8 + tid4 * 2;
                    const int c1 = c0 + 1;
                    const bool ok0 = (c0 < u_cnt) && (t0 + c0 >= t_min) && (t0 + c0 <= q_pos);
                    const bool ok1 = (c1 < u_cnt) && (t0 + c1 >= t_min) && (t0 + c1 <= q_pos);
                    const float x0 = ok0 ? (s[j][0] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float x1 = ok1 ? (s[j][1] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float y0 = ok0 ? (s[j][2] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float y1 = ok1 ? (s[j][3] * kMgAttnScaleLog2e) : -1.0e30f;
                    v0[j * 2]     = x0;
                    v0[j * 2 + 1] = x1;
                    v1[j * 2]     = y0;
                    v1[j * 2 + 1] = y1;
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
            const float alpha0 = (m0 > -1.0e29f) ? mg_fast_ex2(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1.0e29f) ? mg_fast_ex2(m1 - m1_new) : 0.0f;

            float p0_sum = 0.0f;
            float p1_sum = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = sub * 4;
                const float p00 = (v0[b]     > -1.0e29f) ? mg_fast_ex2(v0[b]     - m0_new) : 0.0f;
                const float p01 = (v0[b + 1] > -1.0e29f) ? mg_fast_ex2(v0[b + 1] - m0_new) : 0.0f;
                const float p02 = (v0[b + 2] > -1.0e29f) ? mg_fast_ex2(v0[b + 2] - m0_new) : 0.0f;
                const float p03 = (v0[b + 3] > -1.0e29f) ? mg_fast_ex2(v0[b + 3] - m0_new) : 0.0f;
                const float p10 = (v1[b]     > -1.0e29f) ? mg_fast_ex2(v1[b]     - m1_new) : 0.0f;
                const float p11 = (v1[b + 1] > -1.0e29f) ? mg_fast_ex2(v1[b + 1] - m1_new) : 0.0f;
                const float p12 = (v1[b + 2] > -1.0e29f) ? mg_fast_ex2(v1[b + 2] - m1_new) : 0.0f;
                const float p13 = (v1[b + 3] > -1.0e29f) ? mg_fast_ex2(v1[b + 3] - m1_new) : 0.0f;
                p0_sum += (p00 + p01) + (p02 + p03);
                p1_sum += (p10 + p11) + (p12 + p13);
                pa[sub][0] = pack_bf16x2_rn(p00, p01);
                pa[sub][1] = pack_bf16x2_rn(p10, p11);
                pa[sub][2] = pack_bf16x2_rn(p02, p03);
                pa[sub][3] = pack_bf16x2_rn(p12, p13);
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
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= alpha0;
                    o[nt][1] *= alpha0;
                }
            }
            if (alpha1 != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
        }

        // Wait for V[ti] to land (and ensure all warps finished reading sm_k!)
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Overlap K[ti + 1] load with PV[ti] compute!
        if (ti + 1 < n_tiles) {
            prepare_kv_tile(ti + 1);
            issue_kv_buf(sm_k, k_cache);
        }

        if (tok_active) {
            // Stage B: O[16 Q heads, 128] += P[16, 64] x V[64, 128] (64 MMAs via ldmatrix.x4.trans!)
            const int r_v_off = (ldm_sub & 1) * 8 + ldm_r;
            const int c_v_hi  = ldm_sub >> 1;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t pa0 = pa[sub][0];
                const uint32_t pa1 = pa[sub][1];
                const uint32_t pa2 = pa[sub][2];
                const uint32_t pa3 = pa[sub][3];
                const int rv = sub * 16 + r_v_off;
                #pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const int c8_v = (np * 2 + c_v_hi) ^ (rv & 7);
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans_mg(vb0, vb1, vb2, vb3, &sm_v[rv][c8_v * 8]);
                    mma_bf16_m16n8k16_f32_mg(o[np * 2],     pa0, pa1, pa2, pa3, vb0, vb1);
                    mma_bf16_m16n8k16_f32_mg(o[np * 2 + 1], pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }
        }

        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    if (valid_tok) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const float g_sc = ((gate_gs != nullptr) ? gate_gs[b0 + warp] : 1.0f) * gate_s2;
        const size_t base0 = (static_cast<size_t>(b0 + warp) * kMgHeads + static_cast<size_t>(h_base + grp)) * kMgHeadDim;
        const size_t base1 = (static_cast<size_t>(b0 + warp) * kMgHeads + static_cast<size_t>(h_base + grp + 8)) * kMgHeadDim;
        const size_t gbase0 = static_cast<size_t>(b0 + warp) * qg_step + static_cast<size_t>(h_base + grp) * kMgHeadDim;
        const size_t gbase1 = static_cast<size_t>(b0 + warp) * qg_step + static_cast<size_t>(h_base + grp + 8) * kMgHeadDim;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dc0 = nt * 8 + tid4 * 2;
            const int dc1 = dc0 + 1;
            attn_f16_out[base0 + dc0] = f32_to_f16_rn((o[nt][0] * inv_l0) / (1.0f + mg_fast_exp(-(gate_in[gbase0 + dc0] * g_sc))));
            attn_f16_out[base0 + dc1] = f32_to_f16_rn((o[nt][1] * inv_l0) / (1.0f + mg_fast_exp(-(gate_in[gbase0 + dc1] * g_sc))));
            attn_f16_out[base1 + dc0] = f32_to_f16_rn((o[nt][2] * inv_l1) / (1.0f + mg_fast_exp(-(gate_in[gbase1 + dc0] * g_sc))));
            attn_f16_out[base1 + dc1] = f32_to_f16_rn((o[nt][3] * inv_l1) / (1.0f + mg_fast_exp(-(gate_in[gbase1 + dc1] * g_sc))));
        }
    }
}

// ----------------------------------------------------------------------------
// 7e. 18-Split-KV GQA-16 FlashAttention-2 (`B = 16` Long-Context 16K/64K Decode)
//     - Part kernel: Grid = `(2 kv_heads, ceil(B/8), 18 splits) = 72 CTAs`, Block = `256`
//     - Exact 1.00 wave across all 72 SMs on RTX PRO 4500 with 128x KV reuse,
//       `BK=64`, XOR-swizzled 32 KiB SMEM, `cp.async.cg`, `ldmatrix.x4` / `ldmatrix.x4.trans`!
//     - Merge kernel: Grid = `(32 heads, B)`, Block = `128` (`exp2f` merge + sigmoid gate).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 1) mg_gqa16_splitkv_part_tc(
    const float* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache_base,
    const uint16_t* __restrict__ v_cache_base,
    float* __restrict__ part_o,   // [num_splits, B, 32, 128]
    float* __restrict__ part_m,   // [num_splits, B, 32]
    float* __restrict__ part_l,   // [num_splits, B, 32]
    const int32_t* __restrict__ step_meta,
    int pos_base,
    int is_sliding,
    int cache_cap,
    int B,
    int num_splits,
    const int32_t* __restrict__ slot_ids, // optional (batched block-K DF2 verify!)
    const int32_t* __restrict__ slot_pos,
    int blk_sz,
    int q_stride,
    const uint32_t* __restrict__ tree_meta_opt) {
    const int kv_h   = static_cast<int>(blockIdx.x); // 0..1
    const int by     = static_cast<int>(blockIdx.y);
    const int split  = static_cast<int>(blockIdx.z); // 0..num_splits-1
    const bool batched  = (slot_ids != nullptr);
    const bool has_tree = batched && (tree_meta_opt != nullptr);
    const uint32_t tw0  = has_tree ? tree_meta_opt[32 + by * 2] : 0u;
    const uint32_t tw1  = has_tree ? tree_meta_opt[32 + by * 2 + 1] : 0u;
    const int slot_i = has_tree ? (by >> 2) : (batched ? ((blk_sz > 8) ? (by >> 1) : by) : 0);
    const int u_start = has_tree
        ? static_cast<int>(tw0 & 0xFFu)
        : (batched ? ((blk_sz > 8) ? ((by & 1) * 8) : 0) : 0);
    const int d_start = has_tree ? static_cast<int>((tw0 >> 16) & 0xFFu) : u_start;
    const int chain_len = has_tree ? static_cast<int>((tw0 >> 24) & 0xFFu) : 0;
    const int blk_b0 = has_tree ? ((d_start >= 8) ? 8 : 0) : u_start;
    const int b0     = batched ? (slot_i * blk_sz + u_start) : (by * 8);
    const int b_cnt  = has_tree
        ? static_cast<int>((tw0 >> 8) & 0xFFu)
        : (batched ? ((blk_sz > 8) ? 8 : blk_sz) : ((B - b0 < 8) ? (B - b0) : 8));
    if (b_cnt <= 0) {
        return;
    }
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;                     // 0..7 -> up to 8 tokens
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int tid4   = lane & 3;

    const size_t kv_slot_off = batched
        ? (static_cast<size_t>(slot_ids[slot_i]) * static_cast<size_t>(cache_cap) * kMgKvHeads * kMgHeadDim)
        : 0u;
    const uint16_t* k_cache = k_cache_base + kv_slot_off;
    const uint16_t* v_cache = v_cache_base + kv_slot_off;

    const int p_base      = batched
        ? slot_pos[slot_i]
        : ((pos_base >= 0) ? pos_base : step_meta[1]);
    const int win_cnt     = has_tree ? 8 : b_cnt;
    const int q_pos_first = p_base + blk_b0;
    const int q_pos_last  = p_base + blk_b0 + win_cnt - 1;
    const int t_start_all = (is_sliding && (q_pos_first + 1 > kMgSwaWindow))
        ? (q_pos_first + 1 - kMgSwaWindow) : 0;
    const int t_end_all   = q_pos_last + 1;
    const int total_kv    = t_end_all - t_start_all;
    const int tiles_total = (total_kv + 63) >> 6;
    const int tiles_per   = (tiles_total + num_splits - 1) / num_splits;
    const int t_start     = t_start_all + split * tiles_per * 64;
    const int t_end_raw   = t_start + tiles_per * 64;
    const int t_end       = (t_end_raw < t_end_all) ? t_end_raw : t_end_all;

    const bool valid_tok  = (warp < b_cnt);
    const int  q_pos      = p_base + d_start + warp;
    const int  t_min      = (is_sliding && (q_pos + 1 > kMgSwaWindow)) ? (q_pos + 1 - kMgSwaWindow) : 0;
    const int  h_base     = kv_h * 16;

    const int n_tiles = (t_start < t_end) ? ((t_end - t_start + 63) >> 6) : 0;
    if (n_tiles == 0) {
        if (valid_tok && tid4 == 0) {
            const size_t ml_base = (static_cast<size_t>(split) * static_cast<size_t>(B) + static_cast<size_t>(b0 + warp)) * kMgHeads;
            part_m[ml_base + h_base + grp]     = -1.0e30f;
            part_l[ml_base + h_base + grp]     = 0.0f;
            part_m[ml_base + h_base + grp + 8] = -1.0e30f;
            part_l[ml_base + h_base + grp + 8] = 0.0f;
        }
        return;
    }

    constexpr float kMgAttnScaleLog2e = leansonic::verified::kMgAttnScaleLog2e1501;

    __shared__ uint16_t sm_k[64][128];
    __shared__ uint16_t sm_v[64][128];

    uint32_t q_reg[8][4];
    if (valid_tok) {
        const size_t q_step = (q_stride > 0) ? static_cast<size_t>(q_stride) : static_cast<size_t>(kMgQDim);
        const float* q0 = q_in + static_cast<size_t>(b0 + warp) * q_step + static_cast<size_t>(h_base + grp) * kMgHeadDim;
        const float* q1 = q_in + static_cast<size_t>(b0 + warp) * q_step + static_cast<size_t>(h_base + grp + 8) * kMgHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kc = ks * 16 + tid4 * 2;
            const float2 f0 = *reinterpret_cast<const float2*>(q0 + kc);
            const float2 f1 = *reinterpret_cast<const float2*>(q1 + kc);
            const float2 f2 = *reinterpret_cast<const float2*>(q0 + kc + 8);
            const float2 f3 = *reinterpret_cast<const float2*>(q1 + kc + 8);
            q_reg[ks][0] = pack_bf16x2_rn(f0.x, f0.y);
            q_reg[ks][1] = pack_bf16x2_rn(f1.x, f1.y);
            q_reg[ks][2] = pack_bf16x2_rn(f2.x, f2.y);
            q_reg[ks][3] = pack_bf16x2_rn(f3.x, f3.y);
        }
    }

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f;
    }

    const int ld_r0 = tid >> 4;
    const int ld_c8 = tid & 15;
    const int ld_c  = ld_c8 * 8;

    // Precompute shared K/V ring offsets once per tile (`#1311`: eliminates duplicate `t_abs % cache_cap` for V).
    const uint32_t kv_h_off = static_cast<uint32_t>(kv_h * kMgHeadDim + ld_c);
    uint32_t kv_off_cur[4];
    uint32_t kv_ok_mask = 0u;
    auto prepare_kv_tile = [&](int tile_idx) {
        const int t0 = t_start + tile_idx * 64;
        uint32_t mask = 0u;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = ld_r0 + step * 16;
            const int log_t = t0 + r;
            const bool ok = log_t < t_end;
            int t_abs = ok ? log_t : 0;
            if (ok && chain_len > 0 && log_t >= p_base) {
                const int rel = log_t - p_base;
                const int phys_off = (rel < chain_len)
                    ? static_cast<int>((tw1 >> (rel * 4)) & 0xFu)
                    : 0;
                t_abs = p_base + phys_off;
            }
            const int slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            kv_off_cur[step] = static_cast<uint32_t>(slot) * (kMgKvHeads * kMgHeadDim) + kv_h_off;
            if (ok) mask |= (1u << step);
        }
        kv_ok_mask = mask;
    };
    auto issue_kv_buf = [&](uint16_t (&sm)[64][128], const uint16_t* cache) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = ld_r0 + step * 16;
            const bool ok = ((kv_ok_mask >> step) & 1u) != 0u;
            const int sc8 = ld_c8 ^ (r & 7);
            cp_async_cg_16b_zfill_fa(&sm[r][sc8 * 8], cache + kv_off_cur[step], ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int ldm_r   = lane & 7;
    const int ldm_sub = lane >> 3;

    prepare_kv_tile(0);
    issue_kv_buf(sm_k, k_cache);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        issue_kv_buf(sm_v, v_cache);

        const int t0 = t_start + ti * 64;
        const int u_cnt = (t_end - t0 < 64) ? (t_end - t0) : 64;
        const bool tok_active = valid_tok && (t0 <= q_pos) && (t0 + u_cnt - 1 >= t_min);

        uint32_t pa[4][4];
        if (tok_active) {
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
                    ldmatrix_x4_mg(kb0, kb1, kb2, kb3, &sm_k[r][c8_k * 8]);
                    mma_bf16_m16n8k16_f32_mg(s[pair * 2],     a0, a1, a2, a3, kb0, kb1);
                    mma_bf16_m16n8k16_f32_mg(s[pair * 2 + 1], a0, a1, a2, a3, kb2, kb3);
                }
            }

            const bool full_valid = (u_cnt == 64) && (t0 >= t_min) && (t0 + 63 <= q_pos);
            float v0[16], v1[16];
            float rmax0 = -1.0e30f;
            float rmax1 = -1.0e30f;

            if (full_valid) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x0 = s[j][0] * kMgAttnScaleLog2e;
                    const float x1 = s[j][1] * kMgAttnScaleLog2e;
                    const float y0 = s[j][2] * kMgAttnScaleLog2e;
                    const float y1 = s[j][3] * kMgAttnScaleLog2e;
                    v0[j * 2]     = x0;
                    v0[j * 2 + 1] = x1;
                    v1[j * 2]     = y0;
                    v1[j * 2 + 1] = y1;
                    rmax0 = fmaxf(rmax0, fmaxf(x0, x1));
                    rmax1 = fmaxf(rmax1, fmaxf(y0, y1));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = j * 8 + tid4 * 2;
                    const int c1 = c0 + 1;
                    const bool ok0 = (c0 < u_cnt) && (t0 + c0 >= t_min) && (t0 + c0 <= q_pos);
                    const bool ok1 = (c1 < u_cnt) && (t0 + c1 >= t_min) && (t0 + c1 <= q_pos);
                    const float x0 = ok0 ? (s[j][0] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float x1 = ok1 ? (s[j][1] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float y0 = ok0 ? (s[j][2] * kMgAttnScaleLog2e) : -1.0e30f;
                    const float y1 = ok1 ? (s[j][3] * kMgAttnScaleLog2e) : -1.0e30f;
                    v0[j * 2]     = x0;
                    v0[j * 2 + 1] = x1;
                    v1[j * 2]     = y0;
                    v1[j * 2 + 1] = y1;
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
            const float alpha0 = (m0 > -1.0e29f) ? mg_fast_ex2(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1.0e29f) ? mg_fast_ex2(m1 - m1_new) : 0.0f;

            float p0_sum = 0.0f;
            float p1_sum = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int b = sub * 4;
                const float p00 = (v0[b]     > -1.0e29f) ? mg_fast_ex2(v0[b]     - m0_new) : 0.0f;
                const float p01 = (v0[b + 1] > -1.0e29f) ? mg_fast_ex2(v0[b + 1] - m0_new) : 0.0f;
                const float p02 = (v0[b + 2] > -1.0e29f) ? mg_fast_ex2(v0[b + 2] - m0_new) : 0.0f;
                const float p03 = (v0[b + 3] > -1.0e29f) ? mg_fast_ex2(v0[b + 3] - m0_new) : 0.0f;
                const float p10 = (v1[b]     > -1.0e29f) ? mg_fast_ex2(v1[b]     - m1_new) : 0.0f;
                const float p11 = (v1[b + 1] > -1.0e29f) ? mg_fast_ex2(v1[b + 1] - m1_new) : 0.0f;
                const float p12 = (v1[b + 2] > -1.0e29f) ? mg_fast_ex2(v1[b + 2] - m1_new) : 0.0f;
                const float p13 = (v1[b + 3] > -1.0e29f) ? mg_fast_ex2(v1[b + 3] - m1_new) : 0.0f;
                p0_sum += (p00 + p01) + (p02 + p03);
                p1_sum += (p10 + p11) + (p12 + p13);
                pa[sub][0] = pack_bf16x2_rn(p00, p01);
                pa[sub][1] = pack_bf16x2_rn(p10, p11);
                pa[sub][2] = pack_bf16x2_rn(p02, p03);
                pa[sub][3] = pack_bf16x2_rn(p12, p13);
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
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= alpha0;
                    o[nt][1] *= alpha0;
                }
            }
            if (alpha1 != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        if (ti + 1 < n_tiles) {
            prepare_kv_tile(ti + 1);
            issue_kv_buf(sm_k, k_cache);
        }

        if (tok_active) {
            const int r_v_off = (ldm_sub & 1) * 8 + ldm_r;
            const int c_v_hi  = ldm_sub >> 1;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t pa0 = pa[sub][0];
                const uint32_t pa1 = pa[sub][1];
                const uint32_t pa2 = pa[sub][2];
                const uint32_t pa3 = pa[sub][3];
                const int rv = sub * 16 + r_v_off;
                #pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const int c8_v = (np * 2 + c_v_hi) ^ (rv & 7);
                    uint32_t vb0, vb1, vb2, vb3;
                    ldmatrix_x4_trans_mg(vb0, vb1, vb2, vb3, &sm_v[rv][c8_v * 8]);
                    mma_bf16_m16n8k16_f32_mg(o[np * 2],     pa0, pa1, pa2, pa3, vb0, vb1);
                    mma_bf16_m16n8k16_f32_mg(o[np * 2 + 1], pa0, pa1, pa2, pa3, vb2, vb3);
                }
            }
        }

        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    if (valid_tok) {
        const size_t ml_base = (static_cast<size_t>(split) * static_cast<size_t>(B) + static_cast<size_t>(b0 + warp)) * kMgHeads;
        if (tid4 == 0) {
            part_m[ml_base + h_base + grp]     = m0;
            part_l[ml_base + h_base + grp]     = l0;
            part_m[ml_base + h_base + grp + 8] = m1;
            part_l[ml_base + h_base + grp + 8] = l1;
        }
        const size_t o_base0 = (ml_base + h_base + grp) * kMgHeadDim;
        const size_t o_base1 = (ml_base + h_base + grp + 8) * kMgHeadDim;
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
}

extern "C" __global__ void __launch_bounds__(128, 4) mg_gqa16_splitkv_merge(
    const float* __restrict__ part_o,   // [num_splits, B, 32, 128]
    const float* __restrict__ part_m,   // [num_splits, B, 32]
    const float* __restrict__ part_l,   // [num_splits, B, 32]
    const float* __restrict__ gate_in,  // [B, 32, 128] or strided qkvg_buf + 5120
    uint16_t* __restrict__ attn_f16_out,// [B, 32, 128]
    int B,
    int num_splits,
    const float* __restrict__ gate_gs,
    int g_stride,
    float gate_s2) {
    const int h   = static_cast<int>(blockIdx.x); // 0..31
    const int b   = static_cast<int>(blockIdx.y); // 0..B-1
    const int d   = static_cast<int>(threadIdx.x);// 0..127
    const size_t stride_ml = static_cast<size_t>(B) * kMgHeads;
    const size_t idx_ml    = static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h);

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
            o_all += part_o[s_ml * kMgHeadDim + d] * c;
        }
    }
    const size_t out_off = idx_ml * kMgHeadDim + d;
    const size_t g_step  = (g_stride > 0) ? static_cast<size_t>(g_stride) : static_cast<size_t>(kMgQDim);
    const size_t g_off   = static_cast<size_t>(b) * g_step + static_cast<size_t>(h) * kMgHeadDim + d;
    const float g_sc = ((gate_gs != nullptr) ? gate_gs[b] : 1.0f) * gate_s2;
    const float g = gate_in[g_off] * g_sc;
    attn_f16_out[out_off] = f32_to_f16_rn((o_all / l_all) / (1.0f + mg_fast_exp(-g)));
}

// ----------------------------------------------------------------------------
// 8. Low-Register SM120 NVFP4 LM Head + `output_multiplier` + Tanh Softcap(20.0)
//    4 warps/CTA, Block = 128, Grid = `(ceil(vocab / 4), 1)`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 8) mg_nvfp4_lm_head_softcap_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ logits_out,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= kMgVocab) return;

    const int nblocks32 = kMgD >> 5;
    const int num_k4 = kMgD >> 6;
    const uint4* row_w = reinterpret_cast<const uint4*>(
        w_u8 + static_cast<size_t>(out_row) * static_cast<size_t>(kMgD >> 1));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

    float acc = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const uint4 wv = row_w[blk];
        const float2 sc = fp8_e4m3x2_to_f32x2(mg_load_sc16(w_sc, out_row, blk, num_k4, is_swiz));
        const int xb = blk << 2;
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x4[xb],     x4[xb + 1]), sc.x, acc);
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x4[xb + 2], x4[xb + 3]), sc.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float scaled = acc * sc2 * kMgOutMult;
        logits_out[out_row] = kMgSoftcap * mg_fast_tanh(scaled * (1.0f / kMgSoftcap));
    }
}

// ----------------------------------------------------------------------------
// 8b. Coalesced `LDG.E.128` (`K=128` super-tile) + Tensor Core `mma.m16n8k16`
//     Each 4-thread group reads 64 contiguous bytes (2 full 32B DRAM sectors)
//     per row in ONE `uint4` load, then shuffles into 8 `mma.m16n8k16` ops.
//     Grid = `(ceil(M / 32), ceil(B / 16))`, Block = `128`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) mg_nvfp4_gemm_b16_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_out,
    int M,
    int K,
    int B) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp  = lane >> 2; // 0..7
    const int tid4 = lane & 3;  // 0..3
    const int sh   = tid4 * 8;

    const int n0 = static_cast<int>(blockIdx.x) * 32 + warp * 8;
    if (n0 >= M) return;
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    const int n_row = n0 + grp;
    const bool valid_n = (n_row < M);
    const int nsuper = K >> 7;
    const uint4* row_w4 = valid_n
        ? reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(n_row) * static_cast<size_t>(K >> 1))
        : reinterpret_cast<const uint4*>(w_u8);
    const uint16_t* row_sc2 = valid_n
        ? reinterpret_cast<const uint16_t*>(w_sc + static_cast<size_t>(n_row) * static_cast<size_t>(K >> 4))
        : reinterpret_cast<const uint16_t*>(w_sc);

    const int r_lo = grp;
    const int r_hi = grp + 8;
    const uint32_t* x_lo = (r_lo < b_cnt)
        ? reinterpret_cast<const uint32_t*>(x_f16 + static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(K))
        : nullptr;
    const uint32_t* x_hi = (r_hi < b_cnt)
        ? reinterpret_cast<const uint32_t*>(x_f16 + static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(K))
        : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int sk = 0; sk < nsuper; ++sk) {
        const uint4 wv = valid_n ? row_w4[sk * 4 + tid4] : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc_u = valid_n ? static_cast<uint32_t>(row_sc2[sk * 4 + tid4]) : 0u;
        const int base_blk = sk * 8;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int src = (grp << 2) | sub;
            const uint32_t wx = __shfl_sync(0xFFFFFFFFu, wv.x, src);
            const uint32_t wy = __shfl_sync(0xFFFFFFFFu, wv.y, src);
            const uint32_t wz = __shfl_sync(0xFFFFFFFFu, wv.z, src);
            const uint32_t ww = __shfl_sync(0xFFFFFFFFu, wv.w, src);
            const uint32_t sp = __shfl_sync(0xFFFFFFFFu, sc_u, src);

            {
                const int xk = (base_blk + sub * 2) * 8 + tid4;
                const uint32_t a0 = x_lo ? x_lo[xk]     : 0u;
                const uint32_t a1 = x_hi ? x_hi[xk]     : 0u;
                const uint32_t a2 = x_lo ? x_lo[xk + 4] : 0u;
                const uint32_t a3 = x_hi ? x_hi[xk + 4] : 0u;
                const uint32_t s_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(sp & 0xFFu));
                mma_m16n8k16_f32_f16(d, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(wx >> sh), s_h2),
                    hmul2_u32(e2m1x2_to_f16x2(wy >> sh), s_h2));
            }
            {
                const int xk = (base_blk + sub * 2 + 1) * 8 + tid4;
                const uint32_t a0 = x_lo ? x_lo[xk]     : 0u;
                const uint32_t a1 = x_hi ? x_hi[xk]     : 0u;
                const uint32_t a2 = x_lo ? x_lo[xk + 4] : 0u;
                const uint32_t a3 = x_hi ? x_hi[xk + 4] : 0u;
                const uint32_t s_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(sp >> 8));
                mma_m16n8k16_f32_f16(d, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(wz >> sh), s_h2),
                    hmul2_u32(e2m1x2_to_f16x2(ww >> sh), s_h2));
            }
        }
    }

    const int c0 = n0 + tid4 * 2;
    const int c1 = c0 + 1;
    if (r_lo < b_cnt) {
        if (c0 < M) y_out[static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(M) + c0] = d[0] * sc2;
        if (c1 < M) y_out[static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(M) + c1] = d[1] * sc2;
    }
    if (r_hi < b_cnt) {
        if (c0 < M) y_out[static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(M) + c0] = d[2] * sc2;
        if (c1 < M) y_out[static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(M) + c1] = d[3] * sc2;
    }
}

// ----------------------------------------------------------------------------
// 8c. Coalesced `LDG.E.128` (`K=128` super-tile) + Tensor Core Fused SwiGLU
//     Grid = `(ceil(M / 32), ceil(B / 16))`, Block = `128`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) mg_nvfp4_swiglu_b16_f32(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint16_t* __restrict__ x_f16,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int B) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sh   = tid4 * 8;

    const int n0 = static_cast<int>(blockIdx.x) * 32 + warp * 8;
    if (n0 >= M) return;
    const int b0 = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    const int n_row = n0 + grp;
    const bool valid_n = (n_row < M);
    const int nsuper = K >> 7;
    const size_t w_off = valid_n ? (static_cast<size_t>(n_row) * static_cast<size_t>(K >> 1)) : 0;
    const size_t s_off = valid_n ? (static_cast<size_t>(n_row) * static_cast<size_t>(K >> 4)) : 0;
    const uint4* rg_w4 = reinterpret_cast<const uint4*>(wg_u8 + w_off);
    const uint16_t* rg_sc2 = reinterpret_cast<const uint16_t*>(wg_sc + s_off);
    const uint4* ru_w4 = reinterpret_cast<const uint4*>(wu_u8 + w_off);
    const uint16_t* ru_sc2 = reinterpret_cast<const uint16_t*>(wu_sc + s_off);

    const int r_lo = grp;
    const int r_hi = grp + 8;
    const uint32_t* x_lo = (r_lo < b_cnt)
        ? reinterpret_cast<const uint32_t*>(x_f16 + static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(K))
        : nullptr;
    const uint32_t* x_hi = (r_hi < b_cnt)
        ? reinterpret_cast<const uint32_t*>(x_f16 + static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(K))
        : nullptr;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int sk = 0; sk < nsuper; ++sk) {
        const uint4 wgv = valid_n ? rg_w4[sk * 4 + tid4] : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sg_u = valid_n ? static_cast<uint32_t>(rg_sc2[sk * 4 + tid4]) : 0u;
        const uint4 wuv = valid_n ? ru_w4[sk * 4 + tid4] : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t su_u = valid_n ? static_cast<uint32_t>(ru_sc2[sk * 4 + tid4]) : 0u;
        const int base_blk = sk * 8;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int src = (grp << 2) | sub;
            const uint32_t gx = __shfl_sync(0xFFFFFFFFu, wgv.x, src);
            const uint32_t gy = __shfl_sync(0xFFFFFFFFu, wgv.y, src);
            const uint32_t gz = __shfl_sync(0xFFFFFFFFu, wgv.z, src);
            const uint32_t gw = __shfl_sync(0xFFFFFFFFu, wgv.w, src);
            const uint32_t gsp = __shfl_sync(0xFFFFFFFFu, sg_u, src);

            const uint32_t ux = __shfl_sync(0xFFFFFFFFu, wuv.x, src);
            const uint32_t uy = __shfl_sync(0xFFFFFFFFu, wuv.y, src);
            const uint32_t uz = __shfl_sync(0xFFFFFFFFu, wuv.z, src);
            const uint32_t uw = __shfl_sync(0xFFFFFFFFu, wuv.w, src);
            const uint32_t usp = __shfl_sync(0xFFFFFFFFu, su_u, src);

            {
                const int xk = (base_blk + sub * 2) * 8 + tid4;
                const uint32_t a0 = x_lo ? x_lo[xk]     : 0u;
                const uint32_t a1 = x_hi ? x_hi[xk]     : 0u;
                const uint32_t a2 = x_lo ? x_lo[xk + 4] : 0u;
                const uint32_t a3 = x_hi ? x_hi[xk + 4] : 0u;
                const uint32_t sg_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(gsp & 0xFFu));
                mma_m16n8k16_f32_f16(dg, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(gx >> sh), sg_h2),
                    hmul2_u32(e2m1x2_to_f16x2(gy >> sh), sg_h2));
                const uint32_t su_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(usp & 0xFFu));
                mma_m16n8k16_f32_f16(du, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(ux >> sh), su_h2),
                    hmul2_u32(e2m1x2_to_f16x2(uy >> sh), su_h2));
            }
            {
                const int xk = (base_blk + sub * 2 + 1) * 8 + tid4;
                const uint32_t a0 = x_lo ? x_lo[xk]     : 0u;
                const uint32_t a1 = x_hi ? x_hi[xk]     : 0u;
                const uint32_t a2 = x_lo ? x_lo[xk + 4] : 0u;
                const uint32_t a3 = x_hi ? x_hi[xk + 4] : 0u;
                const uint32_t sg_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(gsp >> 8));
                mma_m16n8k16_f32_f16(dg, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(gz >> sh), sg_h2),
                    hmul2_u32(e2m1x2_to_f16x2(gw >> sh), sg_h2));
                const uint32_t su_h2 = fp8_e4m3_to_f16x2_splat(static_cast<uint8_t>(usp >> 8));
                mma_m16n8k16_f32_f16(du, a0, a1, a2, a3,
                    hmul2_u32(e2m1x2_to_f16x2(uz >> sh), su_h2),
                    hmul2_u32(e2m1x2_to_f16x2(uw >> sh), su_h2));
            }
        }
    }

    auto silu_mul_f16 = [&](float g_raw, float u_raw) -> uint16_t {
        const float g = g_raw * wg_sc2;
        const float u = u_raw * wu_sc2;
        const float sig = 1.0f / (1.0f + mg_fast_exp(-g));
        return f32_to_f16_rn((g * sig) * u);
    };

    const int c0 = n0 + tid4 * 2;
    const int c1 = c0 + 1;
    if (r_lo < b_cnt) {
        if (c0 < M) mid_f16_out[static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(M) + c0] = silu_mul_f16(dg[0], du[0]);
        if (c1 < M) mid_f16_out[static_cast<size_t>(b0 + r_lo) * static_cast<size_t>(M) + c1] = silu_mul_f16(dg[1], du[1]);
    }
    if (r_hi < b_cnt) {
        if (c0 < M) mid_f16_out[static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(M) + c0] = silu_mul_f16(dg[2], du[2]);
        if (c1 < M) mid_f16_out[static_cast<size_t>(b0 + r_hi) * static_cast<size_t>(M) + c1] = silu_mul_f16(dg[3], du[3]);
    }
}

// ----------------------------------------------------------------------------
// 8d. On-the-Fly 2-Term NVFP4 Activation Quantizer (`X_f16 [B, K]` -> `x0 + x1`)
//     Term 0: per-16 NVFP4 of X; Term 1: per-16 NVFP4 of residual `X - dequant(x0)`.
//     Achieves ~8-bit activation accuracy for native `mxf4nvf4.m16n8k64` MMA.
//     Grid = `(1, B)`, Block = `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) mg_quant_f16_to_nvfp4_2term(
    const uint16_t* __restrict__ x_f16,  // [B, K]
    uint8_t* __restrict__ x0_u8,         // [B, K/2]
    uint8_t* __restrict__ x0_sc,         // [B, K/16] ue4m3
    float* __restrict__ x0_gs,           // [B]
    uint8_t* __restrict__ x1_u8,         // [B, K/2]
    uint8_t* __restrict__ x1_sc,         // [B, K/16] ue4m3
    float* __restrict__ x1_gs,           // [B]
    int K) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* x = x_f16 + static_cast<size_t>(row) * static_cast<size_t>(K);
    const int nblocks = K >> 4;

    // Pass 1: vectorized uint4 row amax for Term 0 global scale (`gs0 = amax / (448 * 6)`)
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x);
    const int n_u4 = K >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        const uint4 p = src_u4[i];
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.x >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.y >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.z >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.w >> 16)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float sm_max[8];
    if ((tid & 31) == 0) sm_max[tid >> 5] = amax;
    __syncthreads();
    const bool need_x1 = (x1_u8 != nullptr && x1_sc != nullptr && x1_gs != nullptr);
    __shared__ float gs0_s, inv_gs0_s, gs1_s, inv_gs1_s;
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm_max[w]);
        // Keep gs0 >= 1e-6 and gs1 = gs0 / 8 (residual is ~1/12 of Term 0)
        const float g0 = fmaxf(m * (1.0f / (448.0f * 6.0f)), 1.0e-6f);
        gs0_s = g0;
        inv_gs0_s = 1.0f / g0;
        x0_gs[row] = g0;
        if (need_x1) {
            const float g1 = fmaxf(g0 * (1.0f / 8.0f), 1.0e-7f);
            gs1_s = g1;
            inv_gs1_s = 1.0f / g1;
            x1_gs[row] = g1;
        }
    }
    __syncthreads();

    const float gs0 = gs0_s;
    const float inv_gs0 = inv_gs0_s;
    uint2* dst0_w = reinterpret_cast<uint2*>(x0_u8 + static_cast<size_t>(row) * static_cast<size_t>(K >> 1));
    uint8_t* dst0_s = x0_sc + static_cast<size_t>(row) * static_cast<size_t>(nblocks);

    if (!need_x1) {
        for (int blk = tid; blk < nblocks; blk += 256) {
            const uint4 p0 = src_u4[blk * 2];
            const uint4 p1 = src_u4[blk * 2 + 1];
            float v[16];
            v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
            v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
            v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
            v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
            v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
            v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
            v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
            v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
            v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
            v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
            v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
            v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
            v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
            v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
            v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
            v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
            const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
            dst0_s[blk] = sc0_b;
            const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
            const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            uint8_t pk[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                pk[j] = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            }
            uint2 out_q;
            out_q.x = static_cast<uint32_t>(pk[0]) | (static_cast<uint32_t>(pk[1]) << 8)
                    | (static_cast<uint32_t>(pk[2]) << 16) | (static_cast<uint32_t>(pk[3]) << 24);
            out_q.y = static_cast<uint32_t>(pk[4]) | (static_cast<uint32_t>(pk[5]) << 8)
                    | (static_cast<uint32_t>(pk[6]) << 16) | (static_cast<uint32_t>(pk[7]) << 24);
            dst0_w[blk] = out_q;
        }
        return;
    }

    const float gs1 = gs1_s;
    const float inv_gs1 = inv_gs1_s;
    uint2* dst1_w = reinterpret_cast<uint2*>(x1_u8 + static_cast<size_t>(row) * static_cast<size_t>(K >> 1));
    uint8_t* dst1_s = x1_sc + static_cast<size_t>(row) * static_cast<size_t>(nblocks);

    for (int blk = tid; blk < nblocks; blk += 256) {
        const uint4 p0 = src_u4[blk * 2];
        const uint4 p1 = src_u4[blk * 2 + 1];
        float v[16];
        v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
        v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
        v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
        v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
        v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
        v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
        v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
        v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
        v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
        v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
        v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
        v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
        v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
        v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
        v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
        v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
        const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
        dst0_s[blk] = sc0_b;
        const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
        const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;

        float r[16];
        float rmax = 0.0f;
        uint8_t pk0[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t pk = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            pk0[j] = pk;
            const uint32_t h2 = e2m1x2_to_f16x2(pk);
            const float q0 = f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)) * s0;
            const float q1 = f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * s0;
            r[2 * j]     = v[2 * j] - q0;
            r[2 * j + 1] = v[2 * j + 1] - q1;
            rmax = fmaxf(rmax, fmaxf(fabsf(r[2 * j]), fabsf(r[2 * j + 1])));
        }
        uint2 out_q0;
        out_q0.x = static_cast<uint32_t>(pk0[0]) | (static_cast<uint32_t>(pk0[1]) << 8)
                 | (static_cast<uint32_t>(pk0[2]) << 16) | (static_cast<uint32_t>(pk0[3]) << 24);
        out_q0.y = static_cast<uint32_t>(pk0[4]) | (static_cast<uint32_t>(pk0[5]) << 8)
                 | (static_cast<uint32_t>(pk0[6]) << 16) | (static_cast<uint32_t>(pk0[7]) << 24);
        dst0_w[blk] = out_q0;

        const uint8_t sc1_b = f32_to_ue4m3_rn((rmax * (1.0f / 6.0f)) * inv_gs1);
        dst1_s[blk] = sc1_b;
        const float s1 = fp8_e4m3_to_f32(sc1_b) * gs1;
        const float inv_s1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        uint8_t pk1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk1[j] = f32x2_to_e2m1x2_rn(r[2 * j] * inv_s1, r[2 * j + 1] * inv_s1);
        }
        uint2 out_q1;
        out_q1.x = static_cast<uint32_t>(pk1[0]) | (static_cast<uint32_t>(pk1[1]) << 8)
                 | (static_cast<uint32_t>(pk1[2]) << 16) | (static_cast<uint32_t>(pk1[3]) << 24);
        out_q1.y = static_cast<uint32_t>(pk1[4]) | (static_cast<uint32_t>(pk1[5]) << 8)
                 | (static_cast<uint32_t>(pk1[6]) << 16) | (static_cast<uint32_t>(pk1[7]) << 24);
        dst1_w[blk] = out_q1;
    }
}

// ----------------------------------------------------------------------------
// 8d-2. Fused CenteredRMSNorm (eps=1e-5, K=6656) + 2-Term NVFP4 Quantizer
//       Bit-identical to `mg_rmsnorm_f32` + `mg_quant_f16_to_nvfp4_2term`,
//       eliminating global `norm_buf` round-trip and 104 launches/cycle!
//       Grid = `(1, B)`, Block = `256`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) mg_rmsnorm_quant_2term(
    const float* __restrict__ x_in,      // [B, 6656]
    const uint16_t* __restrict__ w_bf16, // [6656]
    float eps,
    uint8_t* __restrict__ x0_u8,         // [B, 3328]
    uint8_t* __restrict__ x0_sc,         // [B, 416]
    float* __restrict__ x0_gs,           // [B]
    uint8_t* __restrict__ x1_u8,         // [B, 3328]
    uint8_t* __restrict__ x1_sc,         // [B, 416]
    float* __restrict__ x1_gs) {         // [B]
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x = x_in + static_cast<size_t>(row) * kMgD;

    float sq = 0.0f;
    for (int i = tid; i < kMgD; i += 256) {
        const float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm_red[8];
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms_s;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        inv_rms_s = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + eps);
    }
    __syncthreads();
    const float ir = inv_rms_s;

    // Normalize to FP16 in SMEM (13.3 KiB) & compute row amax in the same pass
    __shared__ uint16_t sm_y[kMgD];
    float amax = 0.0f;
    for (int i = tid; i < kMgD; i += 256) {
        const uint16_t h = f32_to_f16_rn(x[i] * ir * (1.0f + bf16_to_f32(w_bf16[i])));
        sm_y[i] = h;
        amax = fmaxf(amax, fabsf(f16_to_f32(h)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if ((tid & 31) == 0) sm_red[tid >> 5] = amax;
    __syncthreads();
    const bool need_x1 = (x1_u8 != nullptr && x1_sc != nullptr && x1_gs != nullptr);
    __shared__ float gs0_s, inv_gs0_s, gs1_s, inv_gs1_s;
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm_red[w]);
        const float g0 = fmaxf(m * (1.0f / (448.0f * 6.0f)), 1.0e-6f);
        gs0_s = g0;
        inv_gs0_s = 1.0f / g0;
        x0_gs[row] = g0;
        if (need_x1) {
            const float g1 = fmaxf(g0 * (1.0f / 8.0f), 1.0e-7f);
            gs1_s = g1;
            inv_gs1_s = 1.0f / g1;
            x1_gs[row] = g1;
        }
    }
    __syncthreads();

    const float gs0 = gs0_s;
    const float inv_gs0 = inv_gs0_s;
    const int nblocks = kMgD >> 4;
    uint8_t* dst0_w = x0_u8 + static_cast<size_t>(row) * (kMgD >> 1);
    uint8_t* dst0_s = x0_sc + static_cast<size_t>(row) * nblocks;

    if (!need_x1) {
        for (int blk = tid; blk < nblocks; blk += 256) {
            const int base = blk * 16;
            float v[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = f16_to_f32(sm_y[base + i]);
                bmax = fmaxf(bmax, fabsf(v[i]));
            }
            const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
            dst0_s[blk] = sc0_b;
            const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
            const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst0_w[blk * 8 + j] = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            }
        }
        return;
    }

    const float gs1 = gs1_s;
    const float inv_gs1 = inv_gs1_s;
    uint8_t* dst1_w = x1_u8 + static_cast<size_t>(row) * (kMgD >> 1);
    uint8_t* dst1_s = x1_sc + static_cast<size_t>(row) * nblocks;

    for (int blk = tid; blk < nblocks; blk += 256) {
        const int base = blk * 16;
        float v[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = f16_to_f32(sm_y[base + i]);
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
        dst0_s[blk] = sc0_b;
        const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
        const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;

        float r[16];
        float rmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t pk = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            dst0_w[blk * 8 + j] = pk;
            const uint32_t h2 = e2m1x2_to_f16x2(pk);
            const float q0 = f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)) * s0;
            const float q1 = f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * s0;
            r[2 * j]     = v[2 * j] - q0;
            r[2 * j + 1] = v[2 * j + 1] - q1;
            rmax = fmaxf(rmax, fmaxf(fabsf(r[2 * j]), fabsf(r[2 * j + 1])));
        }

        const uint8_t sc1_b = f32_to_ue4m3_rn((rmax * (1.0f / 6.0f)) * inv_gs1);
        dst1_s[blk] = sc1_b;
        const float s1 = fp8_e4m3_to_f32(sc1_b) * gs1;
        const float inv_s1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst1_w[blk * 8 + j] = f32x2_to_e2m1x2_rn(r[2 * j] * inv_s1, r[2 * j + 1] * inv_s1);
        }
    }
}

// ----------------------------------------------------------------------------
// 8e. 2-Stage `cp.async.cg` Double-Buffered 128B-Coalesced `2x2` Warp-Tiled
//     Native `mxf4nvf4.m16n8k64` GEMM kernels (2-Term, 1-Term QAT, Fused QKVG, SwiGLU)
//     - `Block = 128` (4 warps): 2 warps on rows (`16+16=32`) x 2 warps on toks (`8+8=16`)
//     - `BK = 256` (`128 B/row`): 100% coalesced 16B `cp.async.cg.shared.global`
//     - Overlaps GDDR7 weight/activation fetches of `s256+1` with `mxf4nvf4` MMA of `s256`,
//       with only ONE `__syncthreads()` per 256-K step!
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void cp_async_cg_16b_zfill(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void cp_async_ca_8b_zfill(
    void* smem_ptr,
    const void* gmem_ptr,
    bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

static __device__ __forceinline__ void cp_async_wait_group_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

static __device__ __forceinline__ void mg_b16_l2_pair_cta_1662(int* m_tile, int* b_tile) {
    if (gridDim.y == 2u) {
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        *m_tile = static_cast<int>(lin >> 1);
        *b_tile = static_cast<int>(lin & 1u);
    } else {
        *m_tile = static_cast<int>(blockIdx.x);
        *b_tile = static_cast<int>(blockIdx.y);
    }
}

static __device__ __forceinline__ void mg_w4a4_gemm_2term_body(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_out,
    int m_cta,
    int b0,
    int M,
    int K,
    int B,
    int is_swiz) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int grp  = lane >> 2;  // 0..7
    const int tid4 = lane & 3;   // 0..3
    const int sfa_row = ((lane & 1) << 3) | grp; // 0..15

    const int w_m = warp >> 1;   // 0 -> rows 0..15, 1 -> rows 16..31
    const int w_t = warp & 1;    // 0 -> toks 0..7,  1 -> toks 8..15

    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    // 2-stage double-buffered SMEM (+4 u32 padding = 144B/row eliminates 8-way bank conflicts!):
    __shared__ uint32_t sm_w[2][32][36];
    __shared__ uint32_t sm_wsc[2][32][4];
    __shared__ uint32_t sm_x0[2][16][36];
    __shared__ uint32_t sm_x1[2][16][36];
    __shared__ uint32_t sm_xs0[2][16][4];
    __shared__ uint32_t sm_xs1[2][16][4];

    const int ld_r = tid >> 3;      // 0..15
    const int ld_c = tid & 7;       // 0..7
    const int k_u4 = K >> 5;        // K / 32
    const int k_sc_u4 = K >> 8;     // K / 256
    const int num_k4 = K >> 6;      // K / 64
    const int n256 = K >> 8;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const bool vw0 = (gr0 < M);
    const bool vw1 = (gr1 < M);
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gw0 = reinterpret_cast<const uint4*>(w_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gw1 = reinterpret_cast<const uint4*>(w_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwsc = reinterpret_cast<const uint4*>(w_sc) + ((!is_swiz && vwsc) ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 16) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x1_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gxs0 = reinterpret_cast<const uint4*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);
    const uint4* gxs1 = reinterpret_cast<const uint4*>(x1_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);

    auto issue_stage = [&](int st, int s256) {
        const int u4_off = s256 * 8;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],      gw0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_w[st][ld_r + 16][ld_c * 4], gw1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],     gx0 + u4_off, vxt);
        cp_async_cg_16b_zfill(&sm_x1[st][ld_r][ld_c * 4],     gx1 + u4_off, vxt);
        if (is_swiz) {
            sm_wsc[st][lane][warp] = (m_cta + lane < M)
                ? mg_load_sc32_swiz(w_sc, m_cta + lane, s256 * 4 + warp, num_k4)
                : 0u;
        } else if (tid < 32) {
            cp_async_cg_16b_zfill(&sm_wsc[st][tid][0], gwsc + s256, vwsc);
        }
        if (tid < 16) {
            cp_async_cg_16b_zfill(&sm_xs0[st][tid][0], gxs0 + s256, vxs);
            cp_async_cg_16b_zfill(&sm_xs1[st][tid][0], gxs1 + s256, vxs);
        }
        cp_async_commit_group();
    };

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr  = w_t * 8 + grp;

    // Prologue: load s256 = 0 into stage 0 and wait before entering the loop
    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s256 = 0; s256 < n256; ++s256) {
        const int cur = s256 & 1;
        const int nxt = cur ^ 1;
        if (s256 + 1 < n256) {
            issue_stage(nxt, s256 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;

            mma_nvfp4_m16n8k64_sm120(c0, a0, a1, a2, a3,
                sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            mma_nvfp4_m16n8k64_sm120(c1, a0, a1, a2, a3,
                sm_x1[cur][tr][c_off], sm_x1[cur][tr][c_off + 4],
                sfa, sm_xs1[cur][tr][sub] & 0x7F7F7F7Fu);
        }

        if (s256 + 1 < n256) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const float g0 = x0_gs[b0 + tok0] * w_sc2;
        const float g1 = x1_gs[b0 + tok0] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] = c0[0] * g0 + c1[0] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] = c0[2] * g0 + c1[2] * g1;
    }
    if (tok1 < b_cnt) {
        const float g0 = x0_gs[b0 + tok1] * w_sc2;
        const float g1 = x1_gs[b0 + tok1] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] = c0[1] * g0 + c1[1] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] = c0[3] * g0 + c1[3] * g1;
    }
}


// Issue #1256 Part B: Fused DFlash-2 Q(4096)+K(1024)+V(1024) 2-term NVFP4 b16 (`128+32+32 = 192` CTAs)
extern "C" __global__ void __launch_bounds__(128, 3) mg_nvfp4_w4a4_df2_qkv_b16_f32(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8, const uint8_t* __restrict__ x1_sc, const float* __restrict__ x1_gs,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int K, int B) {
    const int bx = static_cast<int>(blockIdx.x);
    const uint8_t* w_u8;
    const uint8_t* w_sc;
    float w_sc2;
    float* y_out;
    int m_cta, M;
    if (bx < 128) {
        w_u8 = wq_u8; w_sc = wq_sc; w_sc2 = q_sc2; y_out = q_out; m_cta = bx * 32; M = 4096;
    } else if (bx < 160) {
        w_u8 = wk_u8; w_sc = wk_sc; w_sc2 = k_sc2; y_out = k_out; m_cta = (bx - 128) * 32; M = 1024;
    } else {
        w_u8 = wv_u8; w_sc = wv_sc; w_sc2 = v_sc2; y_out = v_out; m_cta = (bx - 160) * 32; M = 1024;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;
    const int w_m = warp >> 1;
    const int w_t = warp & 1;
    const int b0    = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    __shared__ uint32_t sm_w[2][32][36];
    __shared__ uint32_t sm_wsc[2][32][4];
    __shared__ uint32_t sm_x0[2][16][36];
    __shared__ uint32_t sm_x1[2][16][36];
    __shared__ uint32_t sm_xs0[2][16][4];
    __shared__ uint32_t sm_xs1[2][16][4];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int k_u4 = K >> 5;
    const int k_sc_u4 = K >> 8;
    const int n256 = K >> 8;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const bool vw0 = (gr0 < M);
    const bool vw1 = (gr1 < M);
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gw0 = reinterpret_cast<const uint4*>(w_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gw1 = reinterpret_cast<const uint4*>(w_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwsc = reinterpret_cast<const uint4*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);
    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 16) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x1_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gxs0 = reinterpret_cast<const uint4*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);
    const uint4* gxs1 = reinterpret_cast<const uint4*>(x1_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);

    auto issue_stage = [&](int st, int s256) {
        const int u4_off = s256 * 8;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],      gw0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_w[st][ld_r + 16][ld_c * 4], gw1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],     gx0 + u4_off, vxt);
        cp_async_cg_16b_zfill(&sm_x1[st][ld_r][ld_c * 4],     gx1 + u4_off, vxt);
        if (tid < 32) { cp_async_cg_16b_zfill(&sm_wsc[st][tid][0], gwsc + s256, vwsc); }
        if (tid < 16) {
            cp_async_cg_16b_zfill(&sm_xs0[st][tid][0], gxs0 + s256, vxs);
            cp_async_cg_16b_zfill(&sm_xs1[st][tid][0], gxs1 + s256, vxs);
        }
        cp_async_commit_group();
    };
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr  = w_t * 8 + grp;
    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();
    #pragma unroll 1
    for (int s256 = 0; s256 < n256; ++s256) {
        const int cur = s256 & 1;
        const int nxt = cur ^ 1;
        if (s256 + 1 < n256) { issue_stage(nxt, s256 + 1); }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;
            mma_nvfp4_m16n8k64_sm120(c0, a0, a1, a2, a3, sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4], sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            mma_nvfp4_m16n8k64_sm120(c1, a0, a1, a2, a3, sm_x1[cur][tr][c_off], sm_x1[cur][tr][c_off + 4], sfa, sm_xs1[cur][tr][sub] & 0x7F7F7F7Fu);
        }
        if (s256 + 1 < n256) { cp_async_wait_group_0(); __syncthreads(); }
    }
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const float g0 = x0_gs[b0 + tok0] * w_sc2;
        const float g1 = x1_gs[b0 + tok0] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] = c0[0] * g0 + c1[0] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] = c0[2] * g0 + c1[2] * g1;
    }
    if (tok1 < b_cnt) {
        const float g0 = x0_gs[b0 + tok1] * w_sc2;
        const float g1 = x1_gs[b0 + tok1] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] = c0[1] * g0 + c1[1] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] = c0[3] * g0 + c1[3] * g1;
    }
}

// Issue #1256 Part C (B = 1): 5-layer K+V fused GEMV (`grid = (256, 10)`)
extern "C" __global__ void __launch_bounds__(128, 8) mg_nvfp4_df2_kv5l_gemv_f32(
    const uint64_t* __restrict__ w_u8_ptrs, // [10]
    const uint64_t* __restrict__ w_sc_ptrs, // [10]
    const float* __restrict__ w_sc2s,       // [10]
    const uint16_t* __restrict__ x_f16,     // [1, 6656]
    float* __restrict__ y_out,              // [10, 1, 1024]
    int K) {
    const int p = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= 1024) return;
    const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(w_u8_ptrs[p]);
    const uint8_t* w_sc = reinterpret_cast<const uint8_t*>(w_sc_ptrs[p]);
    const float sc2 = w_sc2s[p];
    const int nblocks32 = K >> 5;
    const uint4* row_w = reinterpret_cast<const uint4*>(w_u8 + static_cast<size_t>(out_row) * static_cast<size_t>(K >> 1));
    const uint16_t* row_sc2 = reinterpret_cast<const uint16_t*>(w_sc + static_cast<size_t>(out_row) * static_cast<size_t>(K >> 4));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
    float acc = 0.0f;
    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const uint4 wv = row_w[blk];
        const float2 sc = fp8_e4m3x2_to_f32x2(row_sc2[blk]);
        const int xb = blk << 2;
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.x, wv.y), x4[xb],     x4[xb + 1]), sc.x, acc);
        acc = fmaf(dot16_nvfp4_h2_f32(make_uint2(wv.z, wv.w), x4[xb + 2], x4[xb + 3]), sc.y, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y_out[static_cast<size_t>(p) * 1024u + out_row] = acc * sc2;
    }
}

// Issue #1256 Part C (B = 2..16): 5-layer K+V fused 2-term b16 (`grid = (32, 1, 10)`)
extern "C" __global__ void __launch_bounds__(128, 3) mg_nvfp4_w4a4_df2_kv5l_b16_f32(
    const uint64_t* __restrict__ w_u8_ptrs, // [10]
    const uint64_t* __restrict__ w_sc_ptrs, // [10]
    const float* __restrict__ w_sc2s,       // [10]
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8, const uint8_t* __restrict__ x1_sc, const float* __restrict__ x1_gs,
    float* __restrict__ y_out_all,          // [10, B, 1024]
    int K, int B) {
    const int p = static_cast<int>(blockIdx.z);
    const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(w_u8_ptrs[p]);
    const uint8_t* w_sc = reinterpret_cast<const uint8_t*>(w_sc_ptrs[p]);
    const float w_sc2 = w_sc2s[p];
    float* y_out = y_out_all + static_cast<size_t>(p) * static_cast<size_t>(B) * 1024u;
    const int M = 1024;
    const int m_cta = static_cast<int>(blockIdx.x) * 32;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;
    const int w_m = warp >> 1;
    const int w_t = warp & 1;
    const int b0    = static_cast<int>(blockIdx.y) * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    __shared__ uint32_t sm_w[2][32][36];
    __shared__ uint32_t sm_wsc[2][32][4];
    __shared__ uint32_t sm_x0[2][16][36];
    __shared__ uint32_t sm_x1[2][16][36];
    __shared__ uint32_t sm_xs0[2][16][4];
    __shared__ uint32_t sm_xs1[2][16][4];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int k_u4 = K >> 5;
    const int k_sc_u4 = K >> 8;
    const int n256 = K >> 8;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const bool vw0 = (gr0 < M);
    const bool vw1 = (gr1 < M);
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gw0 = reinterpret_cast<const uint4*>(w_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gw1 = reinterpret_cast<const uint4*>(w_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwsc = reinterpret_cast<const uint4*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);
    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 16) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x1_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gxs0 = reinterpret_cast<const uint4*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);
    const uint4* gxs1 = reinterpret_cast<const uint4*>(x1_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);

    auto issue_stage = [&](int st, int s256) {
        const int u4_off = s256 * 8;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],      gw0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_w[st][ld_r + 16][ld_c * 4], gw1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],     gx0 + u4_off, vxt);
        cp_async_cg_16b_zfill(&sm_x1[st][ld_r][ld_c * 4],     gx1 + u4_off, vxt);
        if (tid < 32) { cp_async_cg_16b_zfill(&sm_wsc[st][tid][0], gwsc + s256, vwsc); }
        if (tid < 16) {
            cp_async_cg_16b_zfill(&sm_xs0[st][tid][0], gxs0 + s256, vxs);
            cp_async_cg_16b_zfill(&sm_xs1[st][tid][0], gxs1 + s256, vxs);
        }
        cp_async_commit_group();
    };
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr  = w_t * 8 + grp;
    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();
    #pragma unroll 1
    for (int s256 = 0; s256 < n256; ++s256) {
        const int cur = s256 & 1;
        const int nxt = cur ^ 1;
        if (s256 + 1 < n256) { issue_stage(nxt, s256 + 1); }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;
            mma_nvfp4_m16n8k64_sm120(c0, a0, a1, a2, a3, sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4], sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            mma_nvfp4_m16n8k64_sm120(c1, a0, a1, a2, a3, sm_x1[cur][tr][c_off], sm_x1[cur][tr][c_off + 4], sfa, sm_xs1[cur][tr][sub] & 0x7F7F7F7Fu);
        }
        if (s256 + 1 < n256) { cp_async_wait_group_0(); __syncthreads(); }
    }
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const float g0 = x0_gs[b0 + tok0] * w_sc2;
        const float g1 = x1_gs[b0 + tok0] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] = c0[0] * g0 + c1[0] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] = c0[2] * g0 + c1[2] * g1;
    }
    if (tok1 < b_cnt) {
        const float g0 = x0_gs[b0 + tok1] * w_sc2;
        const float g1 = x1_gs[b0 + tok1] * w_sc2;
        if (out_r0 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] = c0[1] * g0 + c1[1] * g1;
        if (out_r1 < M) y_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] = c0[3] * g0 + c1[3] * g1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) mg_nvfp4_w4a4_gemm_b16_splitk(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_part,
    int M,
    int K,
    int B,
    int n_splits,
    int is_swiz) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;
    const int w_m = warp >> 1;
    const int w_t = warp & 1;

    int m_tile = 0, b_tile = 0;
    mg_b16_l2_pair_cta_1662(&m_tile, &b_tile);
    const int m_cta = m_tile * 32;
    const int b0    = b_tile * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;
    const int sp    = static_cast<int>(blockIdx.z);

    const int n256_tot = K >> 8;
    const int s_beg = (n256_tot * sp) / n_splits;
    const int s_end = (n256_tot * (sp + 1)) / n_splits;
    if (s_beg >= s_end) return;

    __shared__ uint32_t sm_w[2][32][36];
    __shared__ uint32_t sm_wsc[2][32][4];
    __shared__ uint32_t sm_x0[2][16][36];
    __shared__ uint32_t sm_x1[2][16][36];
    __shared__ uint32_t sm_xs0[2][16][4];
    __shared__ uint32_t sm_xs1[2][16][4];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int k_u4 = K >> 5;
    const int k_sc_u4 = K >> 8;
    const int num_k4 = K >> 6;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const bool vw0 = (gr0 < M);
    const bool vw1 = (gr1 < M);
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gw0 = reinterpret_cast<const uint4*>(w_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gw1 = reinterpret_cast<const uint4*>(w_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwsc = reinterpret_cast<const uint4*>(w_sc) + ((!is_swiz && vwsc) ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 16) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x1_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gxs0 = reinterpret_cast<const uint4*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);
    const uint4* gxs1 = reinterpret_cast<const uint4*>(x1_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);

    auto issue_stage = [&](int st, int s256) {
        const int u4_off = s256 * 8;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],      gw0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_w[st][ld_r + 16][ld_c * 4], gw1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],     gx0 + u4_off, vxt);
        cp_async_cg_16b_zfill(&sm_x1[st][ld_r][ld_c * 4],     gx1 + u4_off, vxt);
        if (is_swiz) {
            sm_wsc[st][lane][warp] = (m_cta + lane < M)
                ? mg_load_sc32_swiz(w_sc, m_cta + lane, s256 * 4 + warp, num_k4)
                : 0u;
        } else if (tid < 32) {
            cp_async_cg_16b_zfill(&sm_wsc[st][tid][0], gwsc + s256, vwsc);
        }
        if (tid < 16) {
            cp_async_cg_16b_zfill(&sm_xs0[st][tid][0], gxs0 + s256, vxs);
            cp_async_cg_16b_zfill(&sm_xs1[st][tid][0], gxs1 + s256, vxs);
        }
        cp_async_commit_group();
    };

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr  = w_t * 8 + grp;

    issue_stage(0, s_beg);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s256 = s_beg; s256 < s_end; ++s256) {
        const int cur = (s256 - s_beg) & 1;
        const int nxt = cur ^ 1;
        if (s256 + 1 < s_end) {
            issue_stage(nxt, s256 + 1);
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;

            mma_nvfp4_m16n8k64_sm120(c0, a0, a1, a2, a3,
                sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            mma_nvfp4_m16n8k64_sm120(c1, a0, a1, a2, a3,
                sm_x1[cur][tr][c_off], sm_x1[cur][tr][c_off + 4],
                sfa, sm_xs1[cur][tr][sub] & 0x7F7F7F7Fu);
        }
        if (s256 + 1 < s_end) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    float* dst = y_part + static_cast<size_t>(sp) * static_cast<size_t>(B) * static_cast<size_t>(M);
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const float g0 = x0_gs[b0 + tok0] * w_sc2;
        const float g1 = x1_gs[b0 + tok0] * w_sc2;
        if (out_r0 < M) dst[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] = c0[0] * g0 + c1[0] * g1;
        if (out_r1 < M) dst[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] = c0[2] * g0 + c1[2] * g1;
    }
    if (tok1 < b_cnt) {
        const float g0 = x0_gs[b0 + tok1] * w_sc2;
        const float g1 = x1_gs[b0 + tok1] * w_sc2;
        if (out_r0 < M) dst[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] = c0[1] * g0 + c1[1] * g1;
        if (out_r1 < M) dst[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] = c0[3] * g0 + c1[3] * g1;
    }
}

extern "C" __global__ void __launch_bounds__(128, 5) mg_nvfp4_w4a4_gemm_b16(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    int m_tile = 0, b_tile = 0;
    mg_b16_l2_pair_cta_1662(&m_tile, &b_tile);
    mg_w4a4_gemm_2term_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        x1_u8, x1_sc, x1_gs,
        y_out, m_tile * 32, b_tile * 16, M, K, B, is_swiz);
}

// Fused Q + K + V + O_gate (4096 + 256 + 256 + 4096 = 8704 rows -> 272 CTAs, 1 launch, 1 quant!)
extern "C" __global__ void __launch_bounds__(128, 5) mg_nvfp4_w4a4_qkvg_b16(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ wg_u8, const uint8_t* __restrict__ wg_sc, float g_sc2,
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8, const uint8_t* __restrict__ x1_sc, const float* __restrict__ x1_gs,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ g_out,
    int B,
    int is_swiz) {
    int m_tile = 0, b_tile = 0;
    mg_b16_l2_pair_cta_1662(&m_tile, &b_tile);
    const int m_glob = m_tile * 32;
    const uint8_t* w_u8;
    const uint8_t* w_sc;
    float w_sc2;
    float* y_out;
    int m_cta;
    int M;
    if (m_glob < kMgQDim) {
        w_u8 = wq_u8; w_sc = wq_sc; w_sc2 = q_sc2; y_out = q_out; m_cta = m_glob; M = kMgQDim;
    } else if (m_glob < kMgQDim + kMgKvDim) {
        w_u8 = wk_u8; w_sc = wk_sc; w_sc2 = k_sc2; y_out = k_out; m_cta = m_glob - kMgQDim; M = kMgKvDim;
    } else if (m_glob < kMgQDim + 2 * kMgKvDim) {
        w_u8 = wv_u8; w_sc = wv_sc; w_sc2 = v_sc2; y_out = v_out; m_cta = m_glob - (kMgQDim + kMgKvDim); M = kMgKvDim;
    } else {
        w_u8 = wg_u8; w_sc = wg_sc; w_sc2 = g_sc2; y_out = g_out; m_cta = m_glob - (kMgQDim + 2 * kMgKvDim); M = kMgQDim;
    }
    mg_w4a4_gemm_2term_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        x1_u8, x1_sc, x1_gs,
        y_out, m_cta, b_tile * 16, M, kMgD, B, is_swiz);
}

// ----------------------------------------------------------------------------
// 8f. 2-Stage `cp.async.cg` 128B-Coalesced `2x2` Warp-Tiled 1-Term QAT Fused SwiGLU
//     2 x 11.25 KiB = 22.5 KiB SMEM -> 4 CTAs/SM, 1 __syncthreads()/step!
//     Grid = `(ceil(M / 32), ceil(B / 16))`, Block = `128`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) mg_nvfp4_w4a4_swiglu_b16(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;
    const int w_t = warp & 1;

    int m_tile = 0, b_tile = 0;
    mg_b16_l2_pair_cta_1662(&m_tile, &b_tile);
    const int m_cta = m_tile * 32;
    const int b0    = b_tile * 16;
    const int b_cnt = (B - b0 < 16) ? (B - b0) : 16;

    // 2-stage double-buffered SMEM (+4 u32 padding eliminates 8-way bank conflicts!):
    __shared__ uint32_t sm_wg[2][32][36];
    __shared__ uint32_t sm_wu[2][32][36];
    __shared__ uint32_t sm_wsg[2][32][4];
    __shared__ uint32_t sm_wsu[2][32][4];
    __shared__ uint32_t sm_x0[2][16][36];
    __shared__ uint32_t sm_xs0[2][16][4];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int k_u4 = K >> 5;
    const int k_sc_u4 = K >> 8;
    const int num_k4 = K >> 6;
    const int n256 = K >> 8;

    const int gr0 = m_cta + ld_r;
    const int gr1 = m_cta + 16 + ld_r;
    const bool vw0 = (gr0 < M);
    const bool vw1 = (gr1 < M);
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gwg0 = reinterpret_cast<const uint4*>(wg_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gwg1 = reinterpret_cast<const uint4*>(wg_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwu0 = reinterpret_cast<const uint4*>(wu_u8) + (vw0 ? (static_cast<size_t>(gr0) * k_u4 + ld_c) : 0);
    const uint4* gwu1 = reinterpret_cast<const uint4*>(wu_u8) + (vw1 ? (static_cast<size_t>(gr1) * k_u4 + ld_c) : 0);
    const uint4* gwsg = reinterpret_cast<const uint4*>(wg_sc) + ((!is_swiz && vwsc) ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);
    const uint4* gwsu = reinterpret_cast<const uint4*>(wu_sc) + ((!is_swiz && vwsc) ? (static_cast<size_t>(m_cta + tid) * k_sc_u4) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 16) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gxs0 = reinterpret_cast<const uint4*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u4) : 0);

    auto issue_stage = [&](int st, int s256) {
        const int u4_off = s256 * 8;
        cp_async_cg_16b_zfill(&sm_wg[st][ld_r][ld_c * 4],      gwg0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_wg[st][ld_r + 16][ld_c * 4], gwg1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_wu[st][ld_r][ld_c * 4],      gwu0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_wu[st][ld_r + 16][ld_c * 4], gwu1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],      gx0  + u4_off, vxt);
        if (is_swiz) {
            const bool vr = (m_cta + lane < M);
            const int k64 = s256 * 4 + warp;
            sm_wsg[st][lane][warp] = vr ? mg_load_sc32_swiz(wg_sc, m_cta + lane, k64, num_k4) : 0u;
            sm_wsu[st][lane][warp] = vr ? mg_load_sc32_swiz(wu_sc, m_cta + lane, k64, num_k4) : 0u;
        } else if (tid < 32) {
            cp_async_cg_16b_zfill(&sm_wsg[st][tid][0], gwsg + s256, vwsc);
            cp_async_cg_16b_zfill(&sm_wsu[st][tid][0], gwsu + s256, vwsc);
        }
        if (tid < 16) {
            cp_async_cg_16b_zfill(&sm_xs0[st][tid][0], gxs0 + s256, vxs);
        }
        cp_async_commit_group();
    };

    float cg[4] = {0.f, 0.f, 0.f, 0.f};
    float cu[4] = {0.f, 0.f, 0.f, 0.f};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr  = w_t * 8 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s256 = 0; s256 < n256; ++s256) {
        const int cur = s256 & 1;
        const int nxt = cur ^ 1;
        if (s256 + 1 < n256) {
            issue_stage(nxt, s256 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t bx0 = sm_x0[cur][tr][c_off];
            const uint32_t bx1 = sm_x0[cur][tr][c_off + 4];
            const uint32_t sfb = sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu;

            mma_nvfp4_m16n8k64_sm120(cg,
                sm_wg[cur][mr0][c_off], sm_wg[cur][mr1][c_off],
                sm_wg[cur][mr0][c_off + 4], sm_wg[cur][mr1][c_off + 4],
                bx0, bx1, sm_wsg[cur][mrs][sub] & 0x7F7F7F7Fu, sfb);
            mma_nvfp4_m16n8k64_sm120(cu,
                sm_wu[cur][mr0][c_off], sm_wu[cur][mr1][c_off],
                sm_wu[cur][mr0][c_off + 4], sm_wu[cur][mr1][c_off + 4],
                bx0, bx1, sm_wsu[cur][mrs][sub] & 0x7F7F7F7Fu, sfb);
        }

        if (s256 + 1 < n256) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    auto silu_f16 = [](float g, float u) -> uint16_t {
        return f32_to_f16_rn((g / (1.0f + mg_fast_exp(-g))) * u);
    };
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    const int tok0 = w_t * 8 + tid4 * 2;
    const int tok1 = tok0 + 1;
    if (tok0 < b_cnt) {
        const float xs = x0_gs[b0 + tok0];
        if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r0] =
            silu_f16(cg[0] * xs * wg_sc2, cu[0] * xs * wu_sc2);
        if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + tok0) * static_cast<size_t>(M) + out_r1] =
            silu_f16(cg[2] * xs * wg_sc2, cu[2] * xs * wu_sc2);
    }
    if (tok1 < b_cnt) {
        const float xs = x0_gs[b0 + tok1];
        if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r0] =
            silu_f16(cg[1] * xs * wg_sc2, cu[1] * xs * wu_sc2);
        if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + tok1) * static_cast<size_t>(M) + out_r1] =
            silu_f16(cg[3] * xs * wg_sc2, cu[3] * xs * wu_sc2);
    }
}

// ----------------------------------------------------------------------------
// 8g. Wide-Token Prefill (`BM = 64`, `BN = 64`, `BK = 128`, `Block = 256`)
//     2-Stage `cp.async` Native `mxf4nvf4.m16n8k64` — 100% Active W+X Loads,
//     2x Less X L2 Traffic, 4x Register Reuse of W!
//     8 warps = 4 on M (64 rows) x 2 on N (each warp does 4 x n8 = 32 toks -> 64 toks/CTA).
//     Grid = `(ceil(B / 64), ceil(M / 64))`, Block = `256`.
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void mg_w4a4_gemm_2term_b64_body(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_out,
    int m_cta,
    int M,
    int K,
    int B) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int grp  = lane >> 2;  // 0..7
    const int tid4 = lane & 3;   // 0..3
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;   // 0..3 -> 4 x 16 = 64 rows
    const int w_t = warp & 1;    // 0..1 -> 2 x 32 = 64 toks

    const int b0    = static_cast<int>(blockIdx.x) * 64;
    const int b_cnt = (B - b0 < 64) ? (B - b0) : 64;

    // 2-stage SMEM (+4 u32 padding = 80B/row eliminates 4-way bank conflicts!):
    __shared__ uint32_t sm_w[2][64][20];
    __shared__ uint32_t sm_wsc[2][64][2];
    __shared__ uint32_t sm_x0[2][64][20];
    __shared__ uint32_t sm_x1[2][64][20];
    __shared__ uint32_t sm_xs0[2][64][2];
    __shared__ uint32_t sm_xs1[2][64][2];

    const int ld_r = tid >> 2;   // 0..63 (100% active for W, X0, and X1!)
    const int ld_c = tid & 3;    // 0..3 (4 threads x 16B = 64B/row)
    const int k_u4 = K >> 5;
    const int k_sc_u2 = K >> 7;
    const int n128 = K >> 7;

    const bool vw = (m_cta + ld_r) < M;
    const bool vwsc = (tid < 64) && ((m_cta + tid) < M);
    const uint4* gw = reinterpret_cast<const uint4*>(w_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsc = reinterpret_cast<const uint2*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 64) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x1_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);
    const uint2* gxs1 = reinterpret_cast<const uint2*>(x1_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],  gw + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4], gx0 + u4_off, vxt);
        cp_async_cg_16b_zfill(&sm_x1[st][ld_r][ld_c * 4], gx1 + u4_off, vxt);
        if (tid < 64) {
            cp_async_ca_8b_zfill(&sm_wsc[st][tid][0], gwsc + s128, vwsc);
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
            cp_async_ca_8b_zfill(&sm_xs1[st][tid][0], gxs1 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float c0[4][4] = {{0.f}};
    float c1[4][4] = {{0.f}};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr_base = w_t * 32 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tr = tr_base + nt * 8;
                mma_nvfp4_m16n8k64_sm120(c0[nt], a0, a1, a2, a3,
                    sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                    sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
                mma_nvfp4_m16n8k64_sm120(c1[nt], a0, a1, a2, a3,
                    sm_x1[cur][tr][c_off], sm_x1[cur][tr][c_off + 4],
                    sfa, sm_xs1[cur][tr][sub] & 0x7F7F7F7Fu);
            }
        }

        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = w_t * 32 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float g0 = x0_gs[b0 + t0] * w_sc2;
            const float g1 = x1_gs[b0 + t0] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r0] = c0[nt][0] * g0 + c1[nt][0] * g1;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r1] = c0[nt][2] * g0 + c1[nt][2] * g1;
        }
        if (t1 < b_cnt) {
            const float g0 = x0_gs[b0 + t1] * w_sc2;
            const float g1 = x1_gs[b0 + t1] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r0] = c0[nt][1] * g0 + c1[nt][1] * g1;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r1] = c0[nt][3] * g0 + c1[nt][3] * g1;
        }
    }
}

// 1-Term QAT Prefill (`BM = 64`, `BN = 64`, `BK = 128`, `Block = 256`, 19 KiB SMEM -> 4 CTAs/SM!)
// Halves MMA count & X traffic on prefill (`B >= 32`) for RMSNorm-bounded projections (`qkvg`, `o_proj`).
static __device__ __forceinline__ void mg_w4a4_gemm_1term_b64_body(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    float* __restrict__ y_out,
    int m_cta,
    int M,
    int K,
    int B,
    int is_swiz) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;
    const int w_t = warp & 1;

    const int b0    = static_cast<int>(blockIdx.x) * 64;
    const int b_cnt = (B - b0 < 64) ? (B - b0) : 64;

    __shared__ uint32_t sm_w[2][64][20];
    __shared__ uint32_t sm_wsc[2][64][2];
    __shared__ uint32_t sm_x0[2][64][20];
    __shared__ uint32_t sm_xs0[2][64][2];

    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4 = K >> 5;
    const int k_sc_u2 = K >> 7;
    const int n128 = K >> 7;
    const int num_k4 = K >> 6;

    const bool vw = (m_cta + ld_r) < M;
    const bool vwsc = (tid < 64) && ((m_cta + tid) < M);
    const uint4* gw = reinterpret_cast<const uint4*>(w_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsc = reinterpret_cast<const uint2*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 64) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],  gw + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4], gx0 + u4_off, vxt);
        if (tid < 64) {
            if (is_swiz) {
                sm_wsc[st][tid][0] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsc[st][tid][1] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
            } else {
                cp_async_ca_8b_zfill(&sm_wsc[st][tid][0], gwsc + s128, vwsc);
            }
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float c0[4][4] = {{0.f}};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr_base = w_t * 32 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tr = tr_base + nt * 8;
                mma_nvfp4_m16n8k64_sm120(c0[nt], a0, a1, a2, a3,
                    sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                    sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            }
        }

        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = w_t * 32 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float g0 = x0_gs[b0 + t0] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r0] = c0[nt][0] * g0;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r1] = c0[nt][2] * g0;
        }
        if (t1 < b_cnt) {
            const float g0 = x0_gs[b0 + t1] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r0] = c0[nt][1] * g0;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r1] = c0[nt][3] * g0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) mg_nvfp4_w4a4_gemm_b64(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    mg_w4a4_gemm_1term_b64_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        y_out, static_cast<int>(blockIdx.y) * 64, M, K, B, is_swiz);
}

extern "C" __global__ void __launch_bounds__(256, 3) mg_nvfp4_w4a4_qkvg_b64(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ wg_u8, const uint8_t* __restrict__ wg_sc, float g_sc2,
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8, const uint8_t* __restrict__ x1_sc, const float* __restrict__ x1_gs,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ g_out,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    const int m_glob = static_cast<int>(blockIdx.y) * 64;
    const uint8_t* w_u8;
    const uint8_t* w_sc;
    float w_sc2;
    float* y_out;
    int m_cta;
    int M;
    if (m_glob < kMgQDim) {
        w_u8 = wq_u8; w_sc = wq_sc; w_sc2 = q_sc2; y_out = q_out; m_cta = m_glob; M = kMgQDim;
    } else if (m_glob < kMgQDim + kMgKvDim) {
        w_u8 = wk_u8; w_sc = wk_sc; w_sc2 = k_sc2; y_out = k_out; m_cta = m_glob - kMgQDim; M = kMgKvDim;
    } else if (m_glob < kMgQDim + 2 * kMgKvDim) {
        w_u8 = wv_u8; w_sc = wv_sc; w_sc2 = v_sc2; y_out = v_out; m_cta = m_glob - (kMgQDim + kMgKvDim); M = kMgKvDim;
    } else {
        w_u8 = wg_u8; w_sc = wg_sc; w_sc2 = g_sc2; y_out = g_out; m_cta = m_glob - (kMgQDim + 2 * kMgKvDim); M = kMgQDim;
    }
    mg_w4a4_gemm_1term_b64_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        y_out, m_cta, M, kMgD, B, is_swiz);
}

extern "C" __global__ void __launch_bounds__(128, 3) mg_nvfp4_w4a4_qkvg_m32_b64(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ wg_u8, const uint8_t* __restrict__ wg_sc, float g_sc2,
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ g_out,
    int B,
    int is_swiz) {
    const int m_glob = static_cast<int>(blockIdx.y) * 32;
    const uint8_t* w_u8;
    const uint8_t* w_sc;
    float w_sc2;
    float* y_out;
    int m_cta;
    int M;
    if (m_glob < kMgQDim) {
        w_u8 = wq_u8; w_sc = wq_sc; w_sc2 = q_sc2; y_out = q_out; m_cta = m_glob; M = kMgQDim;
    } else if (m_glob < kMgQDim + kMgKvDim) {
        w_u8 = wk_u8; w_sc = wk_sc; w_sc2 = k_sc2; y_out = k_out; m_cta = m_glob - kMgQDim; M = kMgKvDim;
    } else if (m_glob < kMgQDim + 2 * kMgKvDim) {
        w_u8 = wv_u8; w_sc = wv_sc; w_sc2 = v_sc2; y_out = v_out; m_cta = m_glob - (kMgQDim + kMgKvDim); M = kMgKvDim;
    } else {
        w_u8 = wg_u8; w_sc = wg_sc; w_sc2 = g_sc2; y_out = g_out; m_cta = m_glob - (kMgQDim + 2 * kMgKvDim); M = kMgQDim;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;
    const int w_m = warp >> 1; // 0..1 -> 32 rows
    const int w_t = warp & 1;  // 0..1 -> 64 toks
    const int b0    = static_cast<int>(blockIdx.x) * 64;
    const int b_cnt = (B - b0 < 64) ? (B - b0) : 64;

    __shared__ uint32_t sm_w[2][32][20];
    __shared__ uint32_t sm_wsc[2][32][2];
    __shared__ uint32_t sm_x0[2][64][20];
    __shared__ uint32_t sm_xs0[2][64][2];

    const int ld_r = tid >> 2; // 0..31
    const int ld_c = tid & 3;  // 0..3
    constexpr int K = leansonic::verified::kMgD1501;
    constexpr int k_u4 = leansonic::verified::kMgKU4_1501;
    constexpr int k_sc_u2 = leansonic::verified::kMgKScU2_1501;
    constexpr int n128 = leansonic::verified::kMgKScU2_1501;
    constexpr int num_k4 = leansonic::verified::kMgNumK4D1501;

    const bool vw = (m_cta + ld_r) < M;
    const bool vwsc = (tid < 32) && ((m_cta + tid) < M);
    const uint4* gw = reinterpret_cast<const uint4*>(w_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsc = reinterpret_cast<const uint2*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vx0 = (ld_r < b_cnt);
    const bool vx1 = ((ld_r + 32) < b_cnt);
    const bool vxs = (tid < 64) && (tid < b_cnt);
    const uint4* gx0_lo = reinterpret_cast<const uint4*>(x0_u8) + (vx0 ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx0_hi = reinterpret_cast<const uint4*>(x0_u8) + (vx1 ? (static_cast<size_t>(b0 + ld_r + 32) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],       gw + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],      gx0_lo + u4_off, vx0);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r + 32][ld_c * 4], gx0_hi + u4_off, vx1);
        if (tid < 32) {
            if (is_swiz) {
                sm_wsc[st][tid][0] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsc[st][tid][1] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
            } else {
                cp_async_ca_8b_zfill(&sm_wsc[st][tid][0], gwsc + s128, vwsc);
            }
        }
        if (tid < 64) {
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float c0[4][4] = {{0.f}};
    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr_base = w_t * 32 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0][c_off];
            const uint32_t a1 = sm_w[cur][mr1][c_off];
            const uint32_t a2 = sm_w[cur][mr0][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1][c_off + 4];
            const uint32_t sfa = sm_wsc[cur][mrs][sub] & 0x7F7F7F7Fu;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tr = tr_base + nt * 8;
                mma_nvfp4_m16n8k64_sm120(c0[nt], a0, a1, a2, a3,
                    sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                    sfa, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
            }
        }
        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = w_t * 32 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float g0 = x0_gs[b0 + t0] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r0] = c0[nt][0] * g0;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r1] = c0[nt][2] * g0;
        }
        if (t1 < b_cnt) {
            const float g0 = x0_gs[b0 + t1] * w_sc2;
            if (out_r0 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r0] = c0[nt][1] * g0;
            if (out_r1 < M) y_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r1] = c0[nt][3] * g0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_nvfp4_w4a4_swiglu_b64(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;   // 0..3 -> 64 rows
    const int w_t = warp & 1;    // 0..1 -> 64 toks

    const int m_cta = static_cast<int>(blockIdx.y) * 64;
    const int b0    = static_cast<int>(blockIdx.x) * 64;
    const int b_cnt = (B - b0 < 64) ? (B - b0) : 64;

    // 2-stage SMEM (+4 u32 padding = 80B/row eliminates 4-way bank conflicts!):
    __shared__ uint32_t sm_wg[2][64][20];
    __shared__ uint32_t sm_wu[2][64][20];
    __shared__ uint32_t sm_wsg[2][64][2];
    __shared__ uint32_t sm_wsu[2][64][2];
    __shared__ uint32_t sm_x0[2][64][20];
    __shared__ uint32_t sm_xs0[2][64][2];

    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4 = K >> 5;
    const int k_sc_u2 = K >> 7;
    const int n128 = K >> 7;
    const int num_k4 = K >> 6;

    const bool vw = (m_cta + ld_r) < M;
    const bool vwsc = (tid < 64) && ((m_cta + tid) < M);
    const uint4* gwg = reinterpret_cast<const uint4*>(wg_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gwu = reinterpret_cast<const uint4*>(wu_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsg = reinterpret_cast<const uint2*>(wg_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);
    const uint2* gwsu = reinterpret_cast<const uint2*>(wu_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vxt = (ld_r < b_cnt);
    const bool vxs = (tid < 64) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vxt ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_wg[st][ld_r][ld_c * 4], gwg + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_wu[st][ld_r][ld_c * 4], gwu + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4], gx0 + u4_off, vxt);
        if (tid < 64) {
            if (is_swiz) {
                sm_wsg[st][tid][0] = vwsc ? mg_load_sc32_swiz(wg_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsg[st][tid][1] = vwsc ? mg_load_sc32_swiz(wg_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
                sm_wsu[st][tid][0] = vwsc ? mg_load_sc32_swiz(wu_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsu[st][tid][1] = vwsc ? mg_load_sc32_swiz(wu_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
            } else {
                cp_async_ca_8b_zfill(&sm_wsg[st][tid][0], gwsg + s128, vwsc);
                cp_async_ca_8b_zfill(&sm_wsu[st][tid][0], gwsu + s128, vwsc);
            }
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float cg[4][4] = {{0.f}};
    float cu[4][4] = {{0.f}};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr_base = w_t * 32 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t g0 = sm_wg[cur][mr0][c_off];
            const uint32_t g1 = sm_wg[cur][mr1][c_off];
            const uint32_t g2 = sm_wg[cur][mr0][c_off + 4];
            const uint32_t g3 = sm_wg[cur][mr1][c_off + 4];
            const uint32_t sg = sm_wsg[cur][mrs][sub] & 0x7F7F7F7Fu;

            const uint32_t u0 = sm_wu[cur][mr0][c_off];
            const uint32_t u1 = sm_wu[cur][mr1][c_off];
            const uint32_t u2 = sm_wu[cur][mr0][c_off + 4];
            const uint32_t u3 = sm_wu[cur][mr1][c_off + 4];
            const uint32_t su = sm_wsu[cur][mrs][sub] & 0x7F7F7F7Fu;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tr = tr_base + nt * 8;
                const uint32_t bx0 = sm_x0[cur][tr][c_off];
                const uint32_t bx1 = sm_x0[cur][tr][c_off + 4];
                const uint32_t sfb = sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu;
                mma_nvfp4_m16n8k64_sm120(cg[nt], g0, g1, g2, g3, bx0, bx1, sg, sfb);
                mma_nvfp4_m16n8k64_sm120(cu[nt], u0, u1, u2, u3, bx0, bx1, su, sfb);
            }
        }

        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    auto silu_f16 = [](float g, float u) -> uint16_t {
        return f32_to_f16_rn((g / (1.0f + mg_fast_exp(-g))) * u);
    };
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t0 = w_t * 32 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float xs = x0_gs[b0 + t0];
            if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r0] =
                silu_f16(cg[nt][0] * xs * wg_sc2, cu[nt][0] * xs * wu_sc2);
            if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r1] =
                silu_f16(cg[nt][2] * xs * wg_sc2, cu[nt][2] * xs * wu_sc2);
        }
        if (t1 < b_cnt) {
            const float xs = x0_gs[b0 + t1];
            if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r0] =
                silu_f16(cg[nt][1] * xs * wg_sc2, cu[nt][1] * xs * wu_sc2);
            if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r1] =
                silu_f16(cg[nt][3] * xs * wg_sc2, cu[nt][3] * xs * wu_sc2);
        }
    }
}

// ----------------------------------------------------------------------------
// 8h. Ultra-Wide Prefill (`BM = 128`, `BN = 128`, `BK = 128`, `Block = 256`)
//     32 `mxf4nvf4.m16n8k64` MMAs per barrier (4x compute/barrier vs b64!),
//     2x8 register blocking (8x W reuse, 2x X reuse), 44 KiB SMEM (2 CTAs/SM).
//     Grid = `(ceil(B / 128), ceil(M / 128))`, Block = `256`.
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void mg_w4a4_gemm_1term_b128_body(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    float* __restrict__ y_out,
    int m_cta,
    int M,
    int K,
    int B,
    int is_swiz) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int grp  = lane >> 2;  // 0..7
    const int tid4 = lane & 3;   // 0..3
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;   // 0..3 -> 4 x 32 = 128 rows
    const int w_t = warp & 1;    // 0..1 -> 2 x 64 = 128 toks

    const int b0    = static_cast<int>(blockIdx.x) * 128;
    const int b_cnt = (B - b0 < 128) ? (B - b0) : 128;

    // 44 KiB 2-stage SMEM (+4 u32 padding = 80B/row -> 0-way bank conflicts!)
    __shared__ uint32_t sm_w[2][128][20];
    __shared__ uint32_t sm_wsc[2][128][2];
    __shared__ uint32_t sm_x0[2][128][20];
    __shared__ uint32_t sm_xs0[2][128][2];

    const int ld_r = tid >> 2;   // 0..63
    const int ld_c = tid & 3;    // 0..3 (4 threads x 16B = 64B/row)
    const int k_u4 = K >> 5;
    const int k_sc_u2 = K >> 7;
    const int n128 = K >> 7;
    const int num_k4 = K >> 6;

    const bool vw0 = (m_cta + ld_r) < M;
    const bool vw1 = (m_cta + 64 + ld_r) < M;
    const bool vwsc = (tid < 128) && ((m_cta + tid) < M);
    const uint4* gw0 = reinterpret_cast<const uint4*>(w_u8) + (vw0 ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gw1 = reinterpret_cast<const uint4*>(w_u8) + (vw1 ? (static_cast<size_t>(m_cta + 64 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsc = reinterpret_cast<const uint2*>(w_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vx0 = (ld_r < b_cnt);
    const bool vx1 = (64 + ld_r < b_cnt);
    const bool vxs = (tid < 128) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vx0 ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x0_u8) + (vx1 ? (static_cast<size_t>(b0 + 64 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_w[st][ld_r][ld_c * 4],       gw0 + u4_off, vw0);
        cp_async_cg_16b_zfill(&sm_w[st][ld_r + 64][ld_c * 4],  gw1 + u4_off, vw1);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],      gx0 + u4_off, vx0);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r + 64][ld_c * 4], gx1 + u4_off, vx1);
        if (tid < 128) {
            if (is_swiz) {
                sm_wsc[st][tid][0] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsc[st][tid][1] = vwsc ? mg_load_sc32_swiz(w_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
            } else {
                cp_async_ca_8b_zfill(&sm_wsc[st][tid][0], gwsc + s128, vwsc);
            }
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float c0[8][4] = {{0.f}};
    float c1[8][4] = {{0.f}};

    const int mr0_a = w_m * 32 + grp;
    const int mr1_a = mr0_a + 8;
    const int mrs_a = w_m * 32 + sfa_row;
    const int mr0_b = w_m * 32 + 16 + grp;
    const int mr1_b = mr0_b + 8;
    const int mrs_b = w_m * 32 + 16 + sfa_row;
    const int tr_base = w_t * 64 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            const uint32_t a0 = sm_w[cur][mr0_a][c_off];
            const uint32_t a1 = sm_w[cur][mr1_a][c_off];
            const uint32_t a2 = sm_w[cur][mr0_a][c_off + 4];
            const uint32_t a3 = sm_w[cur][mr1_a][c_off + 4];
            const uint32_t sa = sm_wsc[cur][mrs_a][sub] & 0x7F7F7F7Fu;

            const uint32_t b0_w = sm_w[cur][mr0_b][c_off];
            const uint32_t b1_w = sm_w[cur][mr1_b][c_off];
            const uint32_t b2_w = sm_w[cur][mr0_b][c_off + 4];
            const uint32_t b3_w = sm_w[cur][mr1_b][c_off + 4];
            const uint32_t sb   = sm_wsc[cur][mrs_b][sub] & 0x7F7F7F7Fu;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int tr = tr_base + nt * 8;
                const uint32_t bx0 = sm_x0[cur][tr][c_off];
                const uint32_t bx1 = sm_x0[cur][tr][c_off + 4];
                const uint32_t sfb = sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu;
                mma_nvfp4_m16n8k64_sm120(c0[nt], a0, a1, a2, a3, bx0, bx1, sa, sfb);
                mma_nvfp4_m16n8k64_sm120(c1[nt], b0_w, b1_w, b2_w, b3_w, bx0, bx1, sb, sfb);
            }
        }

        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    const int ra0 = m_cta + mr0_a;
    const int ra1 = m_cta + mr1_a;
    const int rb0 = m_cta + mr0_b;
    const int rb1 = m_cta + mr1_b;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int t0 = w_t * 64 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float g0 = x0_gs[b0 + t0] * w_sc2;
            const size_t row_off = static_cast<size_t>(b0 + t0) * static_cast<size_t>(M);
            if (ra0 < M) y_out[row_off + ra0] = c0[nt][0] * g0;
            if (ra1 < M) y_out[row_off + ra1] = c0[nt][2] * g0;
            if (rb0 < M) y_out[row_off + rb0] = c1[nt][0] * g0;
            if (rb1 < M) y_out[row_off + rb1] = c1[nt][2] * g0;
        }
        if (t1 < b_cnt) {
            const float g0 = x0_gs[b0 + t1] * w_sc2;
            const size_t row_off = static_cast<size_t>(b0 + t1) * static_cast<size_t>(M);
            if (ra0 < M) y_out[row_off + ra0] = c0[nt][1] * g0;
            if (ra1 < M) y_out[row_off + ra1] = c0[nt][3] * g0;
            if (rb0 < M) y_out[row_off + rb0] = c1[nt][1] * g0;
            if (rb1 < M) y_out[row_off + rb1] = c1[nt][3] * g0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_nvfp4_w4a4_gemm_b128(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float w_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    float* __restrict__ y_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    mg_w4a4_gemm_1term_b128_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        y_out, static_cast<int>(blockIdx.y) * 128, M, K, B, is_swiz);
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_nvfp4_w4a4_qkvg_b128(
    const uint8_t* __restrict__ wq_u8, const uint8_t* __restrict__ wq_sc, float q_sc2,
    const uint8_t* __restrict__ wk_u8, const uint8_t* __restrict__ wk_sc, float k_sc2,
    const uint8_t* __restrict__ wv_u8, const uint8_t* __restrict__ wv_sc, float v_sc2,
    const uint8_t* __restrict__ wg_u8, const uint8_t* __restrict__ wg_sc, float g_sc2,
    const uint8_t* __restrict__ x0_u8, const uint8_t* __restrict__ x0_sc, const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8, const uint8_t* __restrict__ x1_sc, const float* __restrict__ x1_gs,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ g_out,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    const int m_glob = static_cast<int>(blockIdx.y) * 128;
    const uint8_t* w_u8;
    const uint8_t* w_sc;
    float w_sc2;
    float* y_out;
    int m_cta;
    int M;
    if (m_glob < kMgQDim) {
        w_u8 = wq_u8; w_sc = wq_sc; w_sc2 = q_sc2; y_out = q_out; m_cta = m_glob; M = kMgQDim;
    } else if (m_glob < kMgQDim + kMgKvDim) {
        w_u8 = wk_u8; w_sc = wk_sc; w_sc2 = k_sc2; y_out = k_out; m_cta = m_glob - kMgQDim; M = kMgKvDim;
    } else if (m_glob < kMgQDim + 2 * kMgKvDim) {
        w_u8 = wv_u8; w_sc = wv_sc; w_sc2 = v_sc2; y_out = v_out; m_cta = m_glob - (kMgQDim + kMgKvDim); M = kMgKvDim;
    } else {
        w_u8 = wg_u8; w_sc = wg_sc; w_sc2 = g_sc2; y_out = g_out; m_cta = m_glob - (kMgQDim + 2 * kMgKvDim); M = kMgQDim;
    }
    mg_w4a4_gemm_1term_b128_body(
        w_u8, w_sc, w_sc2,
        x0_u8, x0_sc, x0_gs,
        y_out, m_cta, M, kMgD, B, is_swiz);
}

// Ultra-Wide SwiGLU Prefill (`BM = 64`, `BN = 128`, `BK = 128`, `Block = 256`, 44 KiB SMEM!)
// 8x weight register reuse + 2x X reuse (gate+up) -> 32 MMAs per barrier!
extern "C" __global__ void __launch_bounds__(256, 2) mg_nvfp4_w4a4_swiglu_b128(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float wg_sc2,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float wu_sc2,
    const uint8_t* __restrict__ x0_u8,
    const uint8_t* __restrict__ x0_sc,
    const float* __restrict__ x0_gs,
    const uint8_t* __restrict__ x1_u8,
    const uint8_t* __restrict__ x1_sc,
    const float* __restrict__ x1_gs,
    uint16_t* __restrict__ mid_f16_out,
    int M,
    int K,
    int B,
    int is_swiz) {
    (void)x1_u8; (void)x1_sc; (void)x1_gs;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tid4 = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | grp;

    const int w_m = warp >> 1;   // 0..3 -> 64 rows
    const int w_t = warp & 1;    // 0..1 -> 128 toks

    const int m_cta = static_cast<int>(blockIdx.y) * 64;
    const int b0    = static_cast<int>(blockIdx.x) * 128;
    const int b_cnt = (B - b0 < 128) ? (B - b0) : 128;

    __shared__ uint32_t sm_wg[2][64][20];
    __shared__ uint32_t sm_wu[2][64][20];
    __shared__ uint32_t sm_wsg[2][64][2];
    __shared__ uint32_t sm_wsu[2][64][2];
    __shared__ uint32_t sm_x0[2][128][20];
    __shared__ uint32_t sm_xs0[2][128][2];

    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4 = K >> 5;
    const int k_sc_u2 = K >> 7;
    const int n128 = K >> 7;
    const int num_k4 = K >> 6;

    const bool vw = (m_cta + ld_r) < M;
    const bool vwsc = (tid < 64) && ((m_cta + tid) < M);
    const uint4* gwg = reinterpret_cast<const uint4*>(wg_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gwu = reinterpret_cast<const uint4*>(wu_u8) + (vw ? (static_cast<size_t>(m_cta + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gwsg = reinterpret_cast<const uint2*>(wg_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);
    const uint2* gwsu = reinterpret_cast<const uint2*>(wu_sc) + (vwsc ? (static_cast<size_t>(m_cta + tid) * k_sc_u2) : 0);

    const bool vx0 = (ld_r < b_cnt);
    const bool vx1 = (64 + ld_r < b_cnt);
    const bool vxs = (tid < 128) && (tid < b_cnt);
    const uint4* gx0 = reinterpret_cast<const uint4*>(x0_u8) + (vx0 ? (static_cast<size_t>(b0 + ld_r) * k_u4 + ld_c) : 0);
    const uint4* gx1 = reinterpret_cast<const uint4*>(x0_u8) + (vx1 ? (static_cast<size_t>(b0 + 64 + ld_r) * k_u4 + ld_c) : 0);
    const uint2* gxs0 = reinterpret_cast<const uint2*>(x0_sc) + (vxs ? (static_cast<size_t>(b0 + tid) * k_sc_u2) : 0);

    auto issue_stage = [&](int st, int s128) {
        const int u4_off = s128 * 4;
        cp_async_cg_16b_zfill(&sm_wg[st][ld_r][ld_c * 4],      gwg + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_wu[st][ld_r][ld_c * 4],      gwu + u4_off, vw);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r][ld_c * 4],      gx0 + u4_off, vx0);
        cp_async_cg_16b_zfill(&sm_x0[st][ld_r + 64][ld_c * 4], gx1 + u4_off, vx1);
        if (tid < 64) {
            if (is_swiz) {
                sm_wsg[st][tid][0] = vwsc ? mg_load_sc32_swiz(wg_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsg[st][tid][1] = vwsc ? mg_load_sc32_swiz(wg_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
                sm_wsu[st][tid][0] = vwsc ? mg_load_sc32_swiz(wu_sc, m_cta + tid, s128 * 2, num_k4) : 0u;
                sm_wsu[st][tid][1] = vwsc ? mg_load_sc32_swiz(wu_sc, m_cta + tid, s128 * 2 + 1, num_k4) : 0u;
            } else {
                cp_async_ca_8b_zfill(&sm_wsg[st][tid][0], gwsg + s128, vwsc);
                cp_async_ca_8b_zfill(&sm_wsu[st][tid][0], gwsu + s128, vwsc);
            }
        }
        if (tid < 128) {
            cp_async_ca_8b_zfill(&sm_xs0[st][tid][0], gxs0 + s128, vxs);
        }
        cp_async_commit_group();
    };

    float cg[8][4] = {{0.f}};
    float cu[8][4] = {{0.f}};

    const int mr0 = w_m * 16 + grp;
    const int mr1 = mr0 + 8;
    const int mrs = w_m * 16 + sfa_row;
    const int tr_base = w_t * 64 + grp;

    issue_stage(0, 0);
    cp_async_wait_group_0();
    __syncthreads();

    #pragma unroll 1
    for (int s128 = 0; s128 < n128; ++s128) {
        const int cur = s128 & 1;
        const int nxt = cur ^ 1;
        if (s128 + 1 < n128) {
            issue_stage(nxt, s128 + 1);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int c_off = sub * 8 + tid4;
            {
                const uint32_t g0 = sm_wg[cur][mr0][c_off];
                const uint32_t g1 = sm_wg[cur][mr1][c_off];
                const uint32_t g2 = sm_wg[cur][mr0][c_off + 4];
                const uint32_t g3 = sm_wg[cur][mr1][c_off + 4];
                const uint32_t sg = sm_wsg[cur][mrs][sub] & 0x7F7F7F7Fu;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int tr = tr_base + nt * 8;
                    mma_nvfp4_m16n8k64_sm120(cg[nt], g0, g1, g2, g3,
                        sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                        sg, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
                }
            }
            {
                const uint32_t u0 = sm_wu[cur][mr0][c_off];
                const uint32_t u1 = sm_wu[cur][mr1][c_off];
                const uint32_t u2 = sm_wu[cur][mr0][c_off + 4];
                const uint32_t u3 = sm_wu[cur][mr1][c_off + 4];
                const uint32_t su = sm_wsu[cur][mrs][sub] & 0x7F7F7F7Fu;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int tr = tr_base + nt * 8;
                    mma_nvfp4_m16n8k64_sm120(cu[nt], u0, u1, u2, u3,
                        sm_x0[cur][tr][c_off], sm_x0[cur][tr][c_off + 4],
                        su, sm_xs0[cur][tr][sub] & 0x7F7F7F7Fu);
                }
            }
        }

        if (s128 + 1 < n128) {
            cp_async_wait_group_0();
            __syncthreads();
        }
    }

    auto silu_f16 = [](float g, float u) -> uint16_t {
        return f32_to_f16_rn((g / (1.0f + mg_fast_exp(-g))) * u);
    };
    const int out_r0 = m_cta + mr0;
    const int out_r1 = m_cta + mr1;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int t0 = w_t * 64 + nt * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < b_cnt) {
            const float xs = x0_gs[b0 + t0];
            if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r0] =
                silu_f16(cg[nt][0] * xs * wg_sc2, cu[nt][0] * xs * wu_sc2);
            if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + t0) * static_cast<size_t>(M) + out_r1] =
                silu_f16(cg[nt][2] * xs * wg_sc2, cu[nt][2] * xs * wu_sc2);
        }
        if (t1 < b_cnt) {
            const float xs = x0_gs[b0 + t1];
            if (out_r0 < M) mid_f16_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r0] =
                silu_f16(cg[nt][1] * xs * wg_sc2, cu[nt][1] * xs * wu_sc2);
            if (out_r1 < M) mid_f16_out[static_cast<size_t>(b0 + t1) * static_cast<size_t>(M) + out_r1] =
                silu_f16(cg[nt][3] * xs * wg_sc2, cu[nt][3] * xs * wu_sc2);
        }
    }
}

// ----------------------------------------------------------------------------
// 8i. cuBLASLt NVFP4 Prefill Helpers: Scale Swizzle + Per-Token Post-Scale + SwiGLU
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_swizzle_nvfp4_scales(
    const uint8_t* __restrict__ src_lin,
    uint8_t* __restrict__ dst_swiz,
    int k_blocks,
    int B) {
    const int num_k4 = (k_blocks + 3) >> 2;
    const int rows_pad = ((B + 127) >> 7) << 7;
    const size_t total = static_cast<size_t>(rows_pad) * static_cast<size_t>(num_k4 * 4);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(idx / static_cast<size_t>(num_k4 * 4));
        const int kb = static_cast<int>(idx % static_cast<size_t>(num_k4 * 4));
        const int rt = r >> 7;
        const int r_in = r & 127;
        const int r32 = r_in & 31;
        const int r4 = r_in >> 5;
        const int ct = kb >> 2;
        const int c4 = kb & 3;
        const size_t off = (static_cast<size_t>(rt) * num_k4 + ct) * 512 + r32 * 16 + r4 * 4 + c4;
        dst_swiz[off] = (r < B && kb < k_blocks)
            ? src_lin[static_cast<size_t>(r) * k_blocks + kb]
            : 0u;
    }
}

extern "C" __global__ void mg_scale_rows_f32(
    float* __restrict__ y,
    const float* __restrict__ x0_gs,
    int M,
    int B) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const float gs = (x0_gs != nullptr) ? x0_gs[b] : 1.0f;
    const int m4 = M >> 2;
    float4* row = reinterpret_cast<float4*>(y + static_cast<size_t>(b) * M);
    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < m4;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        float4 v = row[i];
        v.x *= gs; v.y *= gs; v.z *= gs; v.w *= gs;
        row[i] = v;
    }
}

extern "C" __global__ void mg_swiglu_scale_f32_to_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ x0_gs,
    uint16_t* __restrict__ mid_f16,
    int M,
    int B) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const float gs = (x0_gs != nullptr) ? x0_gs[b] : 1.0f;
    const int m4 = M >> 2;
    const float4* g_row = reinterpret_cast<const float4*>(gate + static_cast<size_t>(b) * M);
    const float4* u_row = reinterpret_cast<const float4*>(up + static_cast<size_t>(b) * M);
    uint2* out_row = reinterpret_cast<uint2*>(mid_f16 + static_cast<size_t>(b) * M);
    auto silu_f16 = [](float g, float u) -> uint16_t {
        return f32_to_f16_rn((g / (1.0f + mg_fast_exp(-g))) * u);
    };
    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < m4;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        const float4 g = g_row[i];
        const float4 u = u_row[i];
        const uint16_t h0 = silu_f16(g.x * gs, u.x * gs);
        const uint16_t h1 = silu_f16(g.y * gs, u.y * gs);
        const uint16_t h2 = silu_f16(g.z * gs, u.z * gs);
        const uint16_t h3 = silu_f16(g.w * gs, u.w * gs);
        uint2 packed;
        packed.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        packed.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        out_row[i] = packed;
    }
}

// ----------------------------------------------------------------------------
// 8j. Fused Prefill & Decode Elementwise Chains (v3.7.0 Lever 2)
//     - mg_swizzle_sc_off: cuBLASLt VEC16_UE4M3 128x4 swizzle offset
//     - mg_swiglu_quant_swizzle_nvfp4: BF16 Gate+Up -> SMEM FP16 -> NVFP4 + swizzled scales (0 mid DRAM!)
//     - mg_quant_f16_to_nvfp4_swizzle: FP16 -> 1-term NVFP4 + direct swizzled scales (0 swizzle launch!)
//     - mg_post_norm_res_add_prenorm_quant: PostNorm(br*gs) + ResAdd + Next PreNorm + NVFP4 Quant (+Swizzle)
// ----------------------------------------------------------------------------
static __device__ __forceinline__ size_t mg_swizzle_sc_off(int r, int kb, int num_k4) {
    const int rt   = r >> 7;
    const int r_in = r & 127;
    return (static_cast<size_t>(rt) * num_k4 + (kb >> 2)) * 512
         + (r_in & 31) * 16 + (r_in >> 5) * 4 + (kb & 3);
}

extern "C" __global__ void __launch_bounds__(512, 1) mg_swiglu_quant_swizzle_nvfp4(
    const uint16_t* __restrict__ gu_bf16,   // [B, 2 * 19968] BF16 (row = [gate(19968), up(19968)])
    const float* in_gs,                     // [B] (may alias out_gs; read before syncthreads)
    float gate_s2,
    float up_s2,
    uint8_t* __restrict__ x0_u8,            // [B, 9984]
    uint8_t* __restrict__ x0_sc_swiz,       // [rows_pad, 1248] swizzled
    float* out_gs,                          // [B]
    int B) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int nblocks = leansonic::verified::kMgInterNBlocks1501; // 1248 (exact multiple of 4!)
    constexpr int num_k4  = leansonic::verified::kMgInterNumK4_1501;  // 312
    if (row >= B) {
        for (int blk = tid; blk < nblocks; blk += 512) {
            x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = 0u;
        }
        return;
    }

    const float gs = in_gs[row];
    const float gs_g = gs * gate_s2;
    const float gs_u = gs * up_s2;
    const size_t row_base = static_cast<size_t>(row) * (2 * kMgInter);
    const uint4* g_row = reinterpret_cast<const uint4*>(gu_bf16 + row_base);
    const uint4* u_row = reinterpret_cast<const uint4*>(gu_bf16 + row_base + kMgInter);
    constexpr int n_u4 = leansonic::verified::kMgInterNU4_1501; // 2496

    // 39,936 B SMEM (39.0 KiB <= 64 KiB carveout, 1 CTA/SM x 512 threads = 16 warps/SM)
    __shared__ uint16_t sm_mid[kMgInter];
    __shared__ float sm_red[16];
    __shared__ float gs0_s, inv_gs0_s;

    auto bf2_silu = [&](uint32_t gp, uint32_t up, uint16_t& h0, uint16_t& h1, float& am) {
        const float g0 = bf16_to_f32(static_cast<uint16_t>(gp & 0xFFFFu)) * gs_g;
        const float g1 = bf16_to_f32(static_cast<uint16_t>(gp >> 16)) * gs_g;
        const float u0 = bf16_to_f32(static_cast<uint16_t>(up & 0xFFFFu)) * gs_u;
        const float u1 = bf16_to_f32(static_cast<uint16_t>(up >> 16)) * gs_u;
        const float v0 = (g0 / (1.0f + mg_fast_exp(-g0))) * u0;
        const float v1 = (g1 / (1.0f + mg_fast_exp(-g1))) * u1;
        h0 = f32_to_f16_rn(v0);
        h1 = f32_to_f16_rn(v1);
        am = fmaxf(am, fmaxf(fabsf(f16_to_f32(h0)), fabsf(f16_to_f32(h1))));
    };

    float amax = 0.0f;
    for (int i = tid; i < n_u4; i += 512) {
        const uint4 gv = g_row[i];
        const uint4 uv = u_row[i];
        uint16_t h[8];
        bf2_silu(gv.x, uv.x, h[0], h[1], amax);
        bf2_silu(gv.y, uv.y, h[2], h[3], amax);
        bf2_silu(gv.z, uv.z, h[4], h[5], amax);
        bf2_silu(gv.w, uv.w, h[6], h[7], amax);
        uint4 out_h;
        out_h.x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
        out_h.y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
        out_h.z = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
        out_h.w = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
        *reinterpret_cast<uint4*>(&sm_mid[i * 8]) = out_h;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if ((tid & 31) == 0) sm_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) m = fmaxf(m, sm_red[w]);
        const float g0 = fmaxf(m * (1.0f / (448.0f * 6.0f)), 1.0e-6f);
        gs0_s = g0;
        inv_gs0_s = 1.0f / g0;
        out_gs[row] = g0;
    }
    __syncthreads();

    const float gs0 = gs0_s;
    const float inv_gs0 = inv_gs0_s;
    uint2* dst0_w = reinterpret_cast<uint2*>(x0_u8 + static_cast<size_t>(row) * (kMgInter >> 1));

    for (int blk = tid; blk < nblocks; blk += 512) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(&sm_mid[blk * 16]);
        const uint4 p1 = *reinterpret_cast<const uint4*>(&sm_mid[blk * 16 + 8]);
        float v[16];
        v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
        v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
        v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
        v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
        v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
        v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
        v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
        v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
        v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
        v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
        v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
        v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
        v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
        v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
        v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
        v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
        const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
        x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = sc0_b;
        const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
        const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk[j] = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
        }
        uint2 out_q;
        out_q.x = static_cast<uint32_t>(pk[0]) | (static_cast<uint32_t>(pk[1]) << 8)
                | (static_cast<uint32_t>(pk[2]) << 16) | (static_cast<uint32_t>(pk[3]) << 24);
        out_q.y = static_cast<uint32_t>(pk[4]) | (static_cast<uint32_t>(pk[5]) << 8)
                | (static_cast<uint32_t>(pk[6]) << 16) | (static_cast<uint32_t>(pk[7]) << 24);
        dst0_w[blk] = out_q;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) mg_quant_f16_to_nvfp4_swizzle(
    const uint16_t* __restrict__ x_f16, // [B, K] (K multiple of 64)
    uint8_t* __restrict__ x0_u8,        // [B, K/2]
    uint8_t* __restrict__ x0_sc_swiz,   // [rows_pad, K/16] swizzled
    float* __restrict__ x0_gs,          // [B]
    int K,
    int B) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = K >> 4;
    const int num_k4  = (nblocks + 3) >> 2;
    if (row >= B) {
        for (int blk = tid; blk < num_k4 * 4; blk += 256) {
            x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = 0u;
        }
        return;
    }
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(row) * K);
    const int n_u4 = K >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        const uint4 p = src_u4[i];
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.x >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.y >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.z >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(f16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu))),
                                 fabsf(f16_to_f32(static_cast<uint16_t>(p.w >> 16)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float sm_red[8];
    __shared__ float gs0_s, inv_gs0_s;
    if ((tid & 31) == 0) sm_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm_red[w]);
        const float g0 = fmaxf(m * (1.0f / (448.0f * 6.0f)), 1.0e-6f);
        gs0_s = g0;
        inv_gs0_s = 1.0f / g0;
        x0_gs[row] = g0;
    }
    __syncthreads();
    const float gs0 = gs0_s;
    const float inv_gs0 = inv_gs0_s;
    uint2* dst0_w = reinterpret_cast<uint2*>(x0_u8 + static_cast<size_t>(row) * (K >> 1));
    for (int blk = tid; blk < nblocks; blk += 256) {
        const uint4 p0 = src_u4[blk * 2];
        const uint4 p1 = src_u4[blk * 2 + 1];
        float v[16];
        v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
        v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
        v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
        v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
        v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
        v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
        v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
        v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
        v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
        v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
        v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
        v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
        v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
        v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
        v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
        v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
        const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
        x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = sc0_b;
        const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
        const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk[j] = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
        }
        uint2 out_q;
        out_q.x = static_cast<uint32_t>(pk[0]) | (static_cast<uint32_t>(pk[1]) << 8)
                | (static_cast<uint32_t>(pk[2]) << 16) | (static_cast<uint32_t>(pk[3]) << 24);
        out_q.y = static_cast<uint32_t>(pk[4]) | (static_cast<uint32_t>(pk[5]) << 8)
                | (static_cast<uint32_t>(pk[6]) << 16) | (static_cast<uint32_t>(pk[7]) << 24);
        dst0_w[blk] = out_q;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) mg_bf16_swiglu_to_f16(
    const uint16_t* __restrict__ gate_bf16, // [B, M] (M multiple of 8)
    const uint16_t* __restrict__ up_bf16,   // [B, M]
    const float* __restrict__ in_gs,        // [B]
    uint16_t* __restrict__ out_f16,         // [B, M]
    int M,
    int B) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= B) return;
    const int n_u4 = M >> 3;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_u4) return;
    const float gs = in_gs[row];
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(n_u4);
    const uint4 g4 = reinterpret_cast<const uint4*>(gate_bf16)[base + idx];
    const uint4 u4 = reinterpret_cast<const uint4*>(up_bf16)[base + idx];
    auto swi = [gs](uint32_t gp, uint32_t up) -> uint32_t {
        const float g0 = bf16_to_f32(static_cast<uint16_t>(gp & 0xFFFFu)) * gs;
        const float g1 = bf16_to_f32(static_cast<uint16_t>(gp >> 16)) * gs;
        const float u0 = bf16_to_f32(static_cast<uint16_t>(up & 0xFFFFu)) * gs;
        const float u1 = bf16_to_f32(static_cast<uint16_t>(up >> 16)) * gs;
        const float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
        const float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
        return static_cast<uint32_t>(f32_to_f16_rn(y0))
             | (static_cast<uint32_t>(f32_to_f16_rn(y1)) << 16);
    };
    uint4 o4;
    o4.x = swi(g4.x, u4.x);
    o4.y = swi(g4.y, u4.y);
    o4.z = swi(g4.z, u4.z);
    o4.w = swi(g4.w, u4.w);
    reinterpret_cast<uint4*>(out_f16)[base + idx] = o4;
}

extern "C" __global__ void __launch_bounds__(256, 2) mg_post_norm_res_add_prenorm_quant(
    const float* __restrict__ branch_in,    // [B, 6656]
    const float* in_gs,                     // [B] or nullptr (may alias x0_gs; read before syncthreads)
    const uint16_t* __restrict__ post_w,    // [6656] BF16
    float post_eps,
    float* __restrict__ residual_io,        // [B, 6656] F32 (updated in-place!)
    const uint16_t* __restrict__ pre_w,     // [6656] BF16 or nullptr (if null, skip prenorm+quant)
    float pre_eps,
    uint8_t* __restrict__ x0_u8,            // [B, 3328]
    uint8_t* __restrict__ x0_sc,            // [B, 416] or nullptr
    uint8_t* __restrict__ x0_sc_swiz,       // [rows_pad, 416] swizzled or nullptr
    float* x0_gs,                           // [B]
    uint8_t* __restrict__ x1_u8,            // [B, 3328] or nullptr
    uint8_t* __restrict__ x1_sc,            // [B, 416] or nullptr
    float* __restrict__ x1_gs,              // [B] or nullptr
    int B,
    int n_splits) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int nblocks = leansonic::verified::kMgDNBlocks1501; // 416 (exact multiple of 4!)
    constexpr int num_k4  = leansonic::verified::kMgNumK4D1501; // 104
    if (row >= B) {
        if (x0_sc_swiz != nullptr) {
            for (int blk = tid; blk < nblocks; blk += 256) {
                x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = 0u;
            }
        }
        return;
    }

    // 26,624 B SMEM (26.0 KiB x 2 CTAs/SM = 52 KiB <= 64 KiB carveout!)
    __shared__ float sm_buf[kMgD];
    __shared__ float sm_red[8];
    __shared__ float inv_rms_s;

    const float br_gs = (in_gs != nullptr) ? in_gs[row] : 1.0f;
    const float4* br4 = reinterpret_cast<const float4*>(branch_in + static_cast<size_t>(row) * kMgD);
    const float4* br4_s1 = (n_splits == 2)
        ? reinterpret_cast<const float4*>(branch_in + static_cast<size_t>(B + row) * kMgD)
        : nullptr;
    constexpr int n_f4 = leansonic::verified::kMgDNF4_1501; // 1664

    float sq = 0.0f;
    if (n_splits == 2) {
        for (int i = tid; i < n_f4; i += 256) {
            const float4 v0 = br4[i];
            const float4 v1 = br4_s1[i];
            const float x0 = (v0.x + v1.x) * br_gs;
            const float x1 = (v0.y + v1.y) * br_gs;
            const float x2 = (v0.z + v1.z) * br_gs;
            const float x3 = (v0.w + v1.w) * br_gs;
            sm_buf[i * 4]     = x0;
            sm_buf[i * 4 + 1] = x1;
            sm_buf[i * 4 + 2] = x2;
            sm_buf[i * 4 + 3] = x3;
            sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
        }
    } else {
        for (int i = tid; i < n_f4; i += 256) {
            const float4 v = br4[i];
            const float x0 = v.x * br_gs;
            const float x1 = v.y * br_gs;
            const float x2 = v.z * br_gs;
            const float x3 = v.w * br_gs;
            sm_buf[i * 4]     = x0;
            sm_buf[i * 4 + 1] = x1;
            sm_buf[i * 4 + 2] = x2;
            sm_buf[i * 4 + 3] = x3;
            sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        inv_rms_s = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + post_eps);
    }
    __syncthreads();
    const float ir_post = inv_rms_s;

    float4* res4 = reinterpret_cast<float4*>(residual_io + static_cast<size_t>(row) * kMgD);
    const uint2* pw2 = reinterpret_cast<const uint2*>(post_w);

    float sq_next = 0.0f;
    for (int i = tid; i < n_f4; i += 256) {
        const float4 r = res4[i];
        const uint2 wp = pw2[i];
        const float w0 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        const float w1 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x >> 16));
        const float w2 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        const float w3 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y >> 16));
        float4 h_new;
        h_new.x = r.x + sm_buf[i * 4]     * ir_post * w0;
        h_new.y = r.y + sm_buf[i * 4 + 1] * ir_post * w1;
        h_new.z = r.z + sm_buf[i * 4 + 2] * ir_post * w2;
        h_new.w = r.w + sm_buf[i * 4 + 3] * ir_post * w3;
        res4[i] = h_new;
        if (pre_w != nullptr) {
            sm_buf[i * 4]     = h_new.x;
            sm_buf[i * 4 + 1] = h_new.y;
            sm_buf[i * 4 + 2] = h_new.z;
            sm_buf[i * 4 + 3] = h_new.w;
            sq_next = fmaf(h_new.x, h_new.x, fmaf(h_new.y, h_new.y, fmaf(h_new.z, h_new.z, fmaf(h_new.w, h_new.w, sq_next))));
        }
    }
    if (pre_w == nullptr) return;

    sq_next = warp_sum(sq_next);
    if ((tid & 31) == 0) sm_red[tid >> 5] = sq_next;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        inv_rms_s = rsqrtf(tot * (1.0f / static_cast<float>(kMgD)) + pre_eps);
    }
    __syncthreads();
    const float ir_pre = inv_rms_s;

    // Normalize in SMEM -> overwrite lower half of sm_buf with FP16 sm_y[6656]!
    // Must sync between reading all sm_buf[i] into registers? Better: use stride-safe pass
    // since each thread owns indices i = tid + k*256; wait: uint16_t sm_y[i*4] aliases sm_buf[i*2]!
    // So convert all 26 floats per thread into local registers FIRST, then __syncthreads(), then write sm_y!
    uint16_t* sm_y = reinterpret_cast<uint16_t*>(sm_buf);
    const uint2* nw2 = reinterpret_cast<const uint2*>(pre_w);
    uint2 loc_h[7]; // ceil(1664 / 256) = 7 groups of 4 FP16 per thread!
    float amax = 0.0f;
    int g_idx = 0;
    for (int i = tid; i < n_f4; i += 256, ++g_idx) {
        const uint2 wp = nw2[i];
        const float w0 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x & 0xFFFFu));
        const float w1 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.x >> 16));
        const float w2 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y & 0xFFFFu));
        const float w3 = 1.0f + bf16_to_f32(static_cast<uint16_t>(wp.y >> 16));
        const uint16_t h0 = f32_to_f16_rn(sm_buf[i * 4]     * ir_pre * w0);
        const uint16_t h1 = f32_to_f16_rn(sm_buf[i * 4 + 1] * ir_pre * w1);
        const uint16_t h2 = f32_to_f16_rn(sm_buf[i * 4 + 2] * ir_pre * w2);
        const uint16_t h3 = f32_to_f16_rn(sm_buf[i * 4 + 3] * ir_pre * w3);
        loc_h[g_idx].x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        loc_h[g_idx].y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f16_to_f32(h0)), fabsf(f16_to_f32(h1))),
                                 fmaxf(fabsf(f16_to_f32(h2)), fabsf(f16_to_f32(h3)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if ((tid & 31) == 0) sm_red[tid >> 5] = amax;
    __syncthreads();

    // Now safe to overwrite sm_buf with sm_y!
    g_idx = 0;
    for (int i = tid; i < n_f4; i += 256, ++g_idx) {
        *reinterpret_cast<uint2*>(&sm_y[i * 4]) = loc_h[g_idx];
    }
    const bool need_x1 = (x1_u8 != nullptr && x1_sc != nullptr && x1_gs != nullptr);
    __shared__ float gs0_s, inv_gs0_s, gs1_s, inv_gs1_s;
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm_red[w]);
        const float g0 = fmaxf(m * (1.0f / (448.0f * 6.0f)), 1.0e-6f);
        gs0_s = g0;
        inv_gs0_s = 1.0f / g0;
        x0_gs[row] = g0;
        if (need_x1) {
            const float g1 = fmaxf(g0 * (1.0f / 8.0f), 1.0e-7f);
            gs1_s = g1;
            inv_gs1_s = 1.0f / g1;
            x1_gs[row] = g1;
        }
    }
    __syncthreads();

    const float gs0 = gs0_s;
    const float inv_gs0 = inv_gs0_s;
    uint2* dst0_w = reinterpret_cast<uint2*>(x0_u8 + static_cast<size_t>(row) * (kMgD >> 1));
    uint8_t* dst0_s = (x0_sc != nullptr) ? (x0_sc + static_cast<size_t>(row) * nblocks) : nullptr;

    if (!need_x1) {
        for (int blk = tid; blk < nblocks; blk += 256) {
            const uint4 p0 = *reinterpret_cast<const uint4*>(&sm_y[blk * 16]);
            const uint4 p1 = *reinterpret_cast<const uint4*>(&sm_y[blk * 16 + 8]);
            float v[16];
            v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
            v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
            v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
            v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
            v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
            v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
            v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
            v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
            v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
            v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
            v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
            v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
            v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
            v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
            v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
            v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
            float bmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
            const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
            if (dst0_s != nullptr) dst0_s[blk] = sc0_b;
            if (x0_sc_swiz != nullptr) x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = sc0_b;
            const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
            const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            uint8_t pk[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                pk[j] = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            }
            uint2 out_q;
            out_q.x = static_cast<uint32_t>(pk[0]) | (static_cast<uint32_t>(pk[1]) << 8)
                    | (static_cast<uint32_t>(pk[2]) << 16) | (static_cast<uint32_t>(pk[3]) << 24);
            out_q.y = static_cast<uint32_t>(pk[4]) | (static_cast<uint32_t>(pk[5]) << 8)
                    | (static_cast<uint32_t>(pk[6]) << 16) | (static_cast<uint32_t>(pk[7]) << 24);
            dst0_w[blk] = out_q;
        }
        return;
    }

    const float gs1 = gs1_s;
    const float inv_gs1 = inv_gs1_s;
    uint2* dst1_w = reinterpret_cast<uint2*>(x1_u8 + static_cast<size_t>(row) * (kMgD >> 1));
    uint8_t* dst1_s = x1_sc + static_cast<size_t>(row) * nblocks;
    for (int blk = tid; blk < nblocks; blk += 256) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(&sm_y[blk * 16]);
        const uint4 p1 = *reinterpret_cast<const uint4*>(&sm_y[blk * 16 + 8]);
        float v[16];
        v[0]  = f16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
        v[1]  = f16_to_f32(static_cast<uint16_t>(p0.x >> 16));
        v[2]  = f16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
        v[3]  = f16_to_f32(static_cast<uint16_t>(p0.y >> 16));
        v[4]  = f16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
        v[5]  = f16_to_f32(static_cast<uint16_t>(p0.z >> 16));
        v[6]  = f16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
        v[7]  = f16_to_f32(static_cast<uint16_t>(p0.w >> 16));
        v[8]  = f16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
        v[9]  = f16_to_f32(static_cast<uint16_t>(p1.x >> 16));
        v[10] = f16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
        v[11] = f16_to_f32(static_cast<uint16_t>(p1.y >> 16));
        v[12] = f16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
        v[13] = f16_to_f32(static_cast<uint16_t>(p1.z >> 16));
        v[14] = f16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
        v[15] = f16_to_f32(static_cast<uint16_t>(p1.w >> 16));
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
        const uint8_t sc0_b = f32_to_ue4m3_rn((bmax * (1.0f / 6.0f)) * inv_gs0);
        if (dst0_s != nullptr) dst0_s[blk] = sc0_b;
        if (x0_sc_swiz != nullptr) x0_sc_swiz[mg_swizzle_sc_off(row, blk, num_k4)] = sc0_b;
        const float s0 = fp8_e4m3_to_f32(sc0_b) * gs0;
        const float inv_s0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        float r[16];
        float rmax = 0.0f;
        uint8_t pk0[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t pk = f32x2_to_e2m1x2_rn(v[2 * j] * inv_s0, v[2 * j + 1] * inv_s0);
            pk0[j] = pk;
            const uint32_t h2 = e2m1x2_to_f16x2(pk);
            const float q0 = f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)) * s0;
            const float q1 = f16_to_f32(static_cast<uint16_t>(h2 >> 16)) * s0;
            r[2 * j]     = v[2 * j] - q0;
            r[2 * j + 1] = v[2 * j + 1] - q1;
            rmax = fmaxf(rmax, fmaxf(fabsf(r[2 * j]), fabsf(r[2 * j + 1])));
        }
        uint2 out_q0;
        out_q0.x = static_cast<uint32_t>(pk0[0]) | (static_cast<uint32_t>(pk0[1]) << 8)
                 | (static_cast<uint32_t>(pk0[2]) << 16) | (static_cast<uint32_t>(pk0[3]) << 24);
        out_q0.y = static_cast<uint32_t>(pk0[4]) | (static_cast<uint32_t>(pk0[5]) << 8)
                 | (static_cast<uint32_t>(pk0[6]) << 16) | (static_cast<uint32_t>(pk0[7]) << 24);
        dst0_w[blk] = out_q0;

        const uint8_t sc1_b = f32_to_ue4m3_rn((rmax * (1.0f / 6.0f)) * inv_gs1);
        dst1_s[blk] = sc1_b;
        const float s1 = fp8_e4m3_to_f32(sc1_b) * gs1;
        const float inv_s1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        uint8_t pk1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk1[j] = f32x2_to_e2m1x2_rn(r[2 * j] * inv_s1, r[2 * j + 1] * inv_s1);
        }
        uint2 out_q1;
        out_q1.x = static_cast<uint32_t>(pk1[0]) | (static_cast<uint32_t>(pk1[1]) << 8)
                 | (static_cast<uint32_t>(pk1[2]) << 16) | (static_cast<uint32_t>(pk1[3]) << 24);
        out_q1.y = static_cast<uint32_t>(pk1[4]) | (static_cast<uint32_t>(pk1[5]) << 8)
                 | (static_cast<uint32_t>(pk1[6]) << 16) | (static_cast<uint32_t>(pk1[7]) << 24);
        dst1_w[blk] = out_q1;
    }
}

// ----------------------------------------------------------------------------
// 10. Multi-Slot Continuous Batching Kernels (`C = 1..16` Concurrent Decode)
// ----------------------------------------------------------------------------
extern "C" __global__ void mg_qk_norm_rope_kv_write_batched(
    float* q_io,
    const float* k_in,
    const float* v_in,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ slot_pos,
    int is_sliding,
    int cache_cap,
    int blk_sz,
    const float* __restrict__ in_gs,
    int row_stride,
    float q_s2,
    float k_s2,
    float v_s2,
    const uint32_t* __restrict__ tree_meta_opt) {
    const int blk  = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int i    = static_cast<int>(threadIdx.x);
    const int slot_i  = (blk_sz > 1) ? (b / blk_sz) : b;
    const int blk_off = (blk_sz > 1) ? (b - slot_i * blk_sz) : 0;
    const int slot_id = slot_ids[slot_i];
    const int pos     = slot_pos[slot_i] + blk_off;
    const int rope_off = (blk_sz > 1 && tree_meta_opt != nullptr)
        ? static_cast<int>(tree_meta_opt[b] & 0xFFFFu)
        : blk_off;
    const int rope_pos = slot_pos[slot_i] + rope_off;
    const float gs    = (in_gs != nullptr) ? in_gs[b] : 1.0f;
    const size_t q_step  = (row_stride > 0) ? static_cast<size_t>(row_stride) : static_cast<size_t>(kMgQDim);
    const size_t kv_step = (row_stride > 0) ? static_cast<size_t>(row_stride) : static_cast<size_t>(kMgKvDim);

    float cos_v = 1.0f;
    float sin_v = 0.0f;
    if (is_sliding) {
        const float freq = mg_fast_rope_freq(2 * i);
        const float ang = static_cast<float>(rope_pos) * freq;
        __sincosf(ang, &sin_v, &cos_v);
    }

    __shared__ float sm[2];
    if (blk < kMgHeads) {
        float* qh = q_io + static_cast<size_t>(b) * q_step + static_cast<size_t>(blk) * kMgHeadDim;
        const float q_sc = gs * q_s2;
        const float x0 = qh[i] * q_sc;
        const float x1 = qh[i + 64] * q_sc;
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kMgHeadDim)) + kMgEpsNorm) * kMgQkScale;
        const float q0 = x0 * inv_rms;
        const float q1 = x1 * inv_rms;
        if (is_sliding) {
            qh[i]      = q0 * cos_v - q1 * sin_v;
            qh[i + 64] = q1 * cos_v + q0 * sin_v;
        } else {
            qh[i]      = q0;
            qh[i + 64] = q1;
        }
    } else {
        const int kv_h = blk - kMgHeads;
        const float* kh = k_in + static_cast<size_t>(b) * kv_step + static_cast<size_t>(kv_h) * kMgHeadDim;
        const float* vh = v_in + static_cast<size_t>(b) * kv_step + static_cast<size_t>(kv_h) * kMgHeadDim;
        const float k_sc = gs * k_s2;
        const float v_sc = gs * v_s2;
        const float x0 = kh[i] * k_sc;
        const float x1 = kh[i + 64] * k_sc;
        float sq = warp_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) sm[i >> 5] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((sm[0] + sm[1]) * (1.0f / static_cast<float>(kMgHeadDim)) + kMgEpsNorm);
        const float k0 = x0 * inv_rms;
        const float k1 = x1 * inv_rms;
        const int kv_slot = is_sliding ? (pos % cache_cap) : pos;
        const size_t base = (static_cast<size_t>(slot_id) * static_cast<size_t>(cache_cap)
                             + static_cast<size_t>(kv_slot)) * kMgKvHeads * kMgHeadDim
                          + static_cast<size_t>(kv_h) * kMgHeadDim;
        if (is_sliding) {
            k_cache[base + i]      = f32_to_bf16_rn(k0 * cos_v - k1 * sin_v);
            k_cache[base + i + 64] = f32_to_bf16_rn(k1 * cos_v + k0 * sin_v);
        } else {
            k_cache[base + i]      = f32_to_bf16_rn(k0);
            k_cache[base + i + 64] = f32_to_bf16_rn(k1);
        }
        v_cache[base + i]      = f32_to_bf16_rn(vh[i] * v_sc);
        v_cache[base + i + 64] = f32_to_bf16_rn(vh[i + 64] * v_sc);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) mg_gqa_attn_gate_batched(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ attn_f16_out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ slot_pos,
    int is_sliding,
    int cache_cap) {
    const int grp_idx = static_cast<int>(blockIdx.x); // 0..3 (8 Q heads per CTA)
    const int b       = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int kv_h    = grp_idx >> 1;
    const int h       = grp_idx * 8 + warp;
    const int slot_id = slot_ids[b];
    const int pos     = slot_pos[b];

    const int t_start = (is_sliding && (pos + 1 > kMgSwaWindow)) ? (pos + 1 - kMgSwaWindow) : 0;
    const int t_end   = pos + 1;

    const size_t q_base = (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h)) * kMgHeadDim;
    const float4 qv = reinterpret_cast<const float4*>(q_in + q_base)[lane];
    const size_t slot_kv_base = static_cast<size_t>(slot_id) * static_cast<size_t>(cache_cap)
                              * kMgKvHeads * kMgHeadDim;

    __shared__ uint16_t sm_k[16][128];
    __shared__ uint16_t sm_v[16][128];

    const int ld_t = tid >> 4;
    const int ld_c = tid & 15;

    float m = -1.0e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    #pragma unroll 1
    for (int t0 = t_start; t0 < t_end; t0 += 16) {
        const int u_cnt = (t_end - t0 < 16) ? (t_end - t0) : 16;
        if (ld_t < u_cnt) {
            const int t_abs = t0 + ld_t;
            const int kv_slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            const size_t kv_off = slot_kv_base
                + (static_cast<size_t>(kv_slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim
                + static_cast<size_t>(ld_c) * 8;
            *reinterpret_cast<uint4*>(&sm_k[ld_t][ld_c * 8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off);
            *reinterpret_cast<uint4*>(&sm_v[ld_t][ld_c * 8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < u_cnt; ++u) {
            const uint2 kv = *reinterpret_cast<const uint2*>(&sm_k[u][lane * 4]);
            const float k0 = __uint_as_float(kv.x << 16);
            const float k1 = __uint_as_float(kv.x & 0xFFFF0000u);
            const float k2 = __uint_as_float(kv.y << 16);
            const float k3 = __uint_as_float(kv.y & 0xFFFF0000u);

            float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
            const float score = warp_sum(dot) * kMgAttnScale;

            const float m_new = fmaxf(m, score);
            const float alpha = mg_fast_exp(m - m_new);
            const float beta  = mg_fast_exp(score - m_new);
            l = l * alpha + beta;

            const uint2 vv = *reinterpret_cast<const uint2*>(&sm_v[u][lane * 4]);
            const float v0 = __uint_as_float(vv.x << 16);
            const float v1 = __uint_as_float(vv.x & 0xFFFF0000u);
            const float v2 = __uint_as_float(vv.y << 16);
            const float v3 = __uint_as_float(vv.y & 0xFFFF0000u);

            o0 = fmaf(o0, alpha, beta * v0);
            o1 = fmaf(o1, alpha, beta * v1);
            o2 = fmaf(o2, alpha, beta * v2);
            o3 = fmaf(o3, alpha, beta * v3);
            m  = m_new;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l;
    const float4 gv = reinterpret_cast<const float4*>(gate_in + q_base)[lane];
    const float s0 = 1.0f / (1.0f + mg_fast_exp(-gv.x));
    const float s1 = 1.0f / (1.0f + mg_fast_exp(-gv.y));
    const float s2 = 1.0f / (1.0f + mg_fast_exp(-gv.z));
    const float s3 = 1.0f / (1.0f + mg_fast_exp(-gv.w));

    const uint32_t h01 = static_cast<uint32_t>(f32_to_f16_rn(o0 * inv_l * s0))
                       | (static_cast<uint32_t>(f32_to_f16_rn(o1 * inv_l * s1)) << 16);
    const uint32_t h23 = static_cast<uint32_t>(f32_to_f16_rn(o2 * inv_l * s2))
                       | (static_cast<uint32_t>(f32_to_f16_rn(o3 * inv_l * s3)) << 16);
    reinterpret_cast<uint2*>(attn_f16_out + q_base)[lane] = make_uint2(h01, h23);
}

// Batched GQA-16 Tensor Core Split-KV Attention (`C = 1..16`, `BK=64`, 4 warps cooperate):
// Each CTA handles 1 `(kv_h, slot, split)` with 16x KV reuse (`mma.m16n8k16` BF16),
// 4 warps share `cp.async.cg` XOR-swizzled `sm_k`/`sm_v` (32 KiB unioned with `red.o`),
// and each warp processes 16 of the 64 keys independently before a single epilogue merge!
extern "C" __global__ void __launch_bounds__(128, 3) mg_gqa16_batched_splitkv_part_tc(
    const float* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ part_o,       // [num_splits, B, 32, 128]
    float* __restrict__ part_m,       // [num_splits, B, 32]
    float* __restrict__ part_l,       // [num_splits, B, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ slot_pos,
    int is_sliding,
    int cache_cap,
    int B,
    int num_splits) {
    const int kv_h    = static_cast<int>(blockIdx.x); // 0..1
    const int b       = static_cast<int>(blockIdx.y); // 0..B-1
    const int split   = static_cast<int>(blockIdx.z); // 0..num_splits-1
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;                     // 0..3 -> 16 keys/warp
    const int lane    = tid & 31;
    const int grp     = lane >> 2;                    // 0..7
    const int tid4    = lane & 3;                     // 0..3
    const int h_base  = kv_h * 16;
    const int slot_id = slot_ids[b];
    const int pos     = slot_pos[b];
    constexpr float kMgAttnScaleLog2e = leansonic::verified::kMgAttnScaleLog2e1501;

    const int t_start_all = (is_sliding && (pos + 1 > kMgSwaWindow)) ? (pos + 1 - kMgSwaWindow) : 0;
    const int t_end_all   = pos + 1;
    const int total_kv    = t_end_all - t_start_all;
    const int tiles_total = (total_kv + 63) >> 6;
    const int tiles_per   = (tiles_total + num_splits - 1) / num_splits;
    const int t_start     = t_start_all + split * tiles_per * 64;
    const int t_end_raw   = t_start + tiles_per * 64;
    const int t_end       = (t_end_raw < t_end_all) ? t_end_raw : t_end_all;

    const size_t ml_base = (static_cast<size_t>(split) * static_cast<size_t>(B) + static_cast<size_t>(b)) * kMgHeads + static_cast<size_t>(h_base);
    if (t_start >= t_end) {
        if (tid < 16) {
            part_m[ml_base + tid] = -1.0e30f;
            part_l[ml_base + tid] = 0.0f;
        }
        return;
    }

    const int n_tiles = (t_end - t_start + 63) >> 6;
    const size_t slot_kv_base = static_cast<size_t>(slot_id) * static_cast<size_t>(cache_cap)
                              * kMgKvHeads * kMgHeadDim;

    __shared__ union {
        struct {
            uint16_t k[64][128];
            uint16_t v[64][128];
        } kv;
        float red_o[4][16][128];
    } smem;
    __shared__ float sm_red_m[4][16];
    __shared__ float sm_red_l[4][16];

    // All 4 warps share the same 16 Q heads for `(b, kv_h)`.
    uint32_t q_reg[8][4];
    {
        const float* q0 = q_in + (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h_base + grp)) * kMgHeadDim;
        const float* q1 = q_in + (static_cast<size_t>(b) * kMgHeads + static_cast<size_t>(h_base + grp + 8)) * kMgHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kc = ks * 16 + tid4 * 2;
            const float2 f0 = *reinterpret_cast<const float2*>(q0 + kc);
            const float2 f1 = *reinterpret_cast<const float2*>(q1 + kc);
            const float2 f2 = *reinterpret_cast<const float2*>(q0 + kc + 8);
            const float2 f3 = *reinterpret_cast<const float2*>(q1 + kc + 8);
            q_reg[ks][0] = pack_bf16x2_rn(f0.x, f0.y);
            q_reg[ks][1] = pack_bf16x2_rn(f1.x, f1.y);
            q_reg[ks][2] = pack_bf16x2_rn(f2.x, f2.y);
            q_reg[ks][3] = pack_bf16x2_rn(f3.x, f3.y);
        }
    }

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f;
    }

    const int ld_r0 = tid >> 4;   // 0..7
    const int ld_c8 = tid & 15;   // 0..15
    const int ld_c  = ld_c8 * 8;
    const int k_off = warp * 16;  // 0, 16, 32, 48

    auto issue_kv_buf = [&](uint16_t (&sm)[64][128], const uint16_t* cache, int tile_idx) {
        const int t0 = t_start + tile_idx * 64;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = ld_r0 + step * 8;
            const bool ok = (t0 + r) < t_end;
            const int t_abs = ok ? (t0 + r) : 0;
            const int kv_slot = is_sliding ? (t_abs % cache_cap) : t_abs;
            const size_t kv_off = slot_kv_base
                + (static_cast<size_t>(kv_slot) * kMgKvHeads + static_cast<size_t>(kv_h)) * kMgHeadDim
                + ld_c;
            const int sc8 = ld_c8 ^ (r & 7);
            cp_async_cg_16b_zfill_fa(&sm[r][sc8 * 8], cache + kv_off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int ldm_r   = lane & 7;
    const int ldm_sub = lane >> 3;

    issue_kv_buf(smem.kv.k, k_cache, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        issue_kv_buf(smem.kv.v, v_cache, ti);

        const int t0 = t_start + ti * 64;
        const int u_cnt = (t_end - t0 < 64) ? (t_end - t0) : 64;
        const bool k_valid = (k_off < u_cnt);

        uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
        if (k_valid) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            const int r_k = k_off + (ldm_sub >> 1) * 8 + ldm_r;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t a0 = q_reg[ks][0];
                const uint32_t a1 = q_reg[ks][1];
                const uint32_t a2 = q_reg[ks][2];
                const uint32_t a3 = q_reg[ks][3];
                const int c8_k = (ks * 2 + (ldm_sub & 1)) ^ ldm_r;
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4_mg(kb0, kb1, kb2, kb3, &smem.kv.k[r_k][c8_k * 8]);
                mma_bf16_m16n8k16_f32_mg(s0, a0, a1, a2, a3, kb0, kb1);
                mma_bf16_m16n8k16_f32_mg(s1, a0, a1, a2, a3, kb2, kb3);
            }

            float x00, x01, x02, x03, y00, y01, y02, y03;
            if (k_off + 16 <= u_cnt) {
                x00 = s0[0] * kMgAttnScaleLog2e;
                x01 = s0[1] * kMgAttnScaleLog2e;
                x02 = s1[0] * kMgAttnScaleLog2e;
                x03 = s1[1] * kMgAttnScaleLog2e;
                y00 = s0[2] * kMgAttnScaleLog2e;
                y01 = s0[3] * kMgAttnScaleLog2e;
                y02 = s1[2] * kMgAttnScaleLog2e;
                y03 = s1[3] * kMgAttnScaleLog2e;
            } else {
                const int c0 = k_off + tid4 * 2;
                const int c1 = c0 + 1;
                const int c2 = k_off + 8 + tid4 * 2;
                const int c3 = c2 + 1;
                x00 = (c0 < u_cnt) ? (s0[0] * kMgAttnScaleLog2e) : -1.0e30f;
                x01 = (c1 < u_cnt) ? (s0[1] * kMgAttnScaleLog2e) : -1.0e30f;
                x02 = (c2 < u_cnt) ? (s1[0] * kMgAttnScaleLog2e) : -1.0e30f;
                x03 = (c3 < u_cnt) ? (s1[1] * kMgAttnScaleLog2e) : -1.0e30f;
                y00 = (c0 < u_cnt) ? (s0[2] * kMgAttnScaleLog2e) : -1.0e30f;
                y01 = (c1 < u_cnt) ? (s0[3] * kMgAttnScaleLog2e) : -1.0e30f;
                y02 = (c2 < u_cnt) ? (s1[2] * kMgAttnScaleLog2e) : -1.0e30f;
                y03 = (c3 < u_cnt) ? (s1[3] * kMgAttnScaleLog2e) : -1.0e30f;
            }

            float rmax0 = fmaxf(fmaxf(x00, x01), fmaxf(x02, x03));
            float rmax1 = fmaxf(fmaxf(y00, y01), fmaxf(y02, y03));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            const float m0_new = fmaxf(m0, rmax0);
            const float m1_new = fmaxf(m1, rmax1);
            const float alpha0 = (m0 > -1.0e29f) ? mg_fast_ex2(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1 > -1.0e29f) ? mg_fast_ex2(m1 - m1_new) : 0.0f;

            const float p00 = (x00 > -1.0e29f) ? mg_fast_ex2(x00 - m0_new) : 0.0f;
            const float p01 = (x01 > -1.0e29f) ? mg_fast_ex2(x01 - m0_new) : 0.0f;
            const float p02 = (x02 > -1.0e29f) ? mg_fast_ex2(x02 - m0_new) : 0.0f;
            const float p03 = (x03 > -1.0e29f) ? mg_fast_ex2(x03 - m0_new) : 0.0f;
            const float p10 = (y00 > -1.0e29f) ? mg_fast_ex2(y00 - m1_new) : 0.0f;
            const float p11 = (y01 > -1.0e29f) ? mg_fast_ex2(y01 - m1_new) : 0.0f;
            const float p12 = (y02 > -1.0e29f) ? mg_fast_ex2(y02 - m1_new) : 0.0f;
            const float p13 = (y03 > -1.0e29f) ? mg_fast_ex2(y03 - m1_new) : 0.0f;

            float p0_sum = (p00 + p01) + (p02 + p03);
            float p1_sum = (p10 + p11) + (p12 + p13);
            p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
            p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
            p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
            p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);

            pa0 = pack_bf16x2_rn(p00, p01);
            pa1 = pack_bf16x2_rn(p10, p11);
            pa2 = pack_bf16x2_rn(p02, p03);
            pa3 = pack_bf16x2_rn(p12, p13);

            l0 = l0 * alpha0 + p0_sum;
            l1 = l1 * alpha1 + p1_sum;
            m0 = m0_new;
            m1 = m1_new;

            if (alpha0 != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][0] *= alpha0;
                    o[nt][1] *= alpha0;
                }
            }
            if (alpha1 != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        if (ti + 1 < n_tiles) {
            issue_kv_buf(smem.kv.k, k_cache, ti + 1);
        }

        if (k_valid) {
            const int rv = k_off + (ldm_sub & 1) * 8 + ldm_r;
            const int c_v_hi = ldm_sub >> 1;
            #pragma unroll
            for (int np = 0; np < 8; ++np) {
                const int c8_v = (np * 2 + c_v_hi) ^ (rv & 7);
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans_mg(vb0, vb1, vb2, vb3, &smem.kv.v[rv][c8_v * 8]);
                mma_bf16_m16n8k16_f32_mg(o[np * 2],     pa0, pa1, pa2, pa3, vb0, vb1);
                mma_bf16_m16n8k16_f32_mg(o[np * 2 + 1], pa0, pa1, pa2, pa3, vb2, vb3);
            }
        }

        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    // Ensure all warps have finished reading smem.kv before reusing union for red_o!
    __syncthreads();
    if (tid4 == 0) {
        sm_red_m[warp][grp]     = m0;
        sm_red_l[warp][grp]     = l0;
        sm_red_m[warp][grp + 8] = m1;
        sm_red_l[warp][grp + 8] = l1;
    }
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dc0 = nt * 8 + tid4 * 2;
        smem.red_o[warp][grp][dc0]         = o[nt][0];
        smem.red_o[warp][grp][dc0 + 1]     = o[nt][1];
        smem.red_o[warp][grp + 8][dc0]     = o[nt][2];
        smem.red_o[warp][grp + 8][dc0 + 1] = o[nt][3];
    }
    __syncthreads();

    // Epilogue merge: each warp merges 4 heads across all 4 partial warps (`lane` owns 4 dims).
    const int d0 = lane * 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int lh = warp * 4 + s;
        float m_all = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_red_l[w][lh] > 0.0f) {
                m_all = fmaxf(m_all, sm_red_m[w][lh]);
            }
        }
        float l_all = 0.0f;
        float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = sm_red_l[w][lh];
            if (lw > 0.0f) {
                const float c = mg_fast_ex2(sm_red_m[w][lh] - m_all);
                l_all += lw * c;
                const float4 ov = *reinterpret_cast<const float4*>(&smem.red_o[w][lh][d0]);
                oa0 = fmaf(ov.x, c, oa0);
                oa1 = fmaf(ov.y, c, oa1);
                oa2 = fmaf(ov.z, c, oa2);
                oa3 = fmaf(ov.w, c, oa3);
            }
        }
        const size_t ml_idx = ml_base + static_cast<size_t>(lh);
        if (lane == 0) {
            part_m[ml_idx] = m_all;
            part_l[ml_idx] = l_all;
        }
        reinterpret_cast<float4*>(part_o + ml_idx * kMgHeadDim)[lane] = make_float4(oa0, oa1, oa2, oa3);
    }
}

// Batched NVFP4 LM Head (`B <= 16`): reads 672 MB weights ONCE for all C slots!
extern "C" __global__ void __launch_bounds__(128, 4) mg_nvfp4_lm_head_softcap_batch_f32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float sc2,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ logits_out,
    int B,
    int is_swiz) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (out_row >= kMgVocab) return;

    const int nblocks32 = kMgD >> 5;
    const int num_k4 = kMgD >> 6;
    const int x_stride4 = kMgD >> 3;
    const uint4* row_w = reinterpret_cast<const uint4*>(
        w_u8 + static_cast<size_t>(out_row) * static_cast<size_t>(kMgD >> 1));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    #pragma unroll 1
    for (int blk = lane; blk < nblocks32; blk += 32) {
        const uint4 wv = row_w[blk];
        const float2 sc = fp8_e4m3x2_to_f32x2(mg_load_sc16(w_sc, out_row, blk, num_k4, is_swiz));
        const uint2 w0 = make_uint2(wv.x, wv.y);
        const uint2 w1 = make_uint2(wv.z, wv.w);
        const int xb = blk << 2;
        for (int b = 0; b < B; ++b) {
            const uint4* x_b = x4 + static_cast<size_t>(b) * x_stride4 + xb;
            acc[b] = fmaf(dot16_nvfp4_h2_f32(w0, x_b[0], x_b[1]), sc.x, acc[b]);
            acc[b] = fmaf(dot16_nvfp4_h2_f32(w1, x_b[2], x_b[3]), sc.y, acc[b]);
        }
    }
    const float scale_tot = sc2 * kMgOutMult;
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0) {
            const float scaled = sum * scale_tot;
            logits_out[static_cast<size_t>(b) * kMgVocab + out_row] =
                kMgSoftcap * mg_fast_tanh(scaled * (1.0f / kMgSoftcap));
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) mg_argmax_batch_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int B) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const float* row = logits + static_cast<size_t>(b) * kMgVocab;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -1.0e30f;
    int best_i = 0;
    for (int i = tid; i < kMgVocab; i += 512) {
        const float v = row[i];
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
        out_ids[b] = bi;
    }
}

// ----------------------------------------------------------------------------
// 8k. Issue `#1273`: Fused Row-Scale + Split-Vocab Greedy Argmax (`0-ULP` Exact)
//     Stage 1: Grid `(198, B)`, Block `256` (1,024 elems/CTA via `float4`, multiplies
//              by `x0_gs[b]` in exact FP32 BEFORE comparison; initial `(-1.0e30f, 0)`).
//     Stage 2: Grid `(1, B)`, Block `256` -> reduces 198 tile winners to `out_ids[b]`.
//     Scratch: `part_v[B * 198]` + `part_i[B * 198]` inside `splitkv_m` (0 B extra VRAM!).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) mg_scale_argmax_part_f32(
    const float* __restrict__ raw_logits,
    const float* __restrict__ x0_gs,
    float* __restrict__ part_v,
    int32_t* __restrict__ part_i,
    int B) {
    const int tile = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float gs = (x0_gs != nullptr) ? x0_gs[b] : 1.0f;
    const int base = tile * 1024 + tid * 4;
    const float* row = raw_logits + static_cast<size_t>(b) * kMgVocab;

    float bv = -1.0e30f;
    int bi = 0;
    if (base + 3 < kMgVocab) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + base);
        const float vals[4] = { v4.x * gs, v4.y * gs, v4.z * gs, v4.w * gs };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = vals[j];
            const int id = base + j;
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
    } else if (base < kMgVocab) {
        for (int j = 0; j < 4 && (base + j) < kMgVocab; ++j) {
            const float v = row[base + j] * gs;
            const int id = base + j;
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int fi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        const int out_off = b * 198 + tile;
        part_v[out_off] = fv;
        part_i[out_off] = fi;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) mg_scale_argmax_reduce_f32(
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    int32_t* __restrict__ out_ids,
    int B) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = b * 198;

    float bv = -1.0e30f;
    int bi = 0;
    if (tid < 198) {
        const float v = part_v[base + tid];
        const int id = part_i[base + tid];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int fi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[b] = fi;
    }
}

// ----------------------------------------------------------------------------
// 9. Single-CTA Greedy Argmax over 202,048 Logits + Step Meta Update
//    Grid: `(1, 1)`, Block: `512`.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512, 1) mg_argmax_step_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ step_meta,
    int advance) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -1.0e30f;
    int best_i = 0;
    for (int i = tid; i < kMgVocab; i += 512) {
        const float v = logits[i];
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
        step_meta[0] = bi;
        if (advance) {
            step_meta[1] += 1;
        }
    }
}
