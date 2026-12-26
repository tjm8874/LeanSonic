#pragma once
// Clean-room Blackwell (`sm_120a`) `0-ULP` Cauchy-Schwarz Certified Proxy LM Head for
// Mistral-5-Nano / NemoChonk (`NC_VOCAB = 262,144`, `NC_DIM = 3,072`, Issue `#1388`).
//
// Supports:
//   - BF16 (`head_mode = 0`, 1.61 GB -> 456 MB proxy = 3.53x less DRAM traffic)
//   - MXFP8 (`head_mode = 1`, 830 MB -> 456 MB proxy = 1.82x less DRAM traffic)
//   - Greedy (`K = 1`, `M = 1..=16`, 100% CUDA Graph safe, optional `*d_pos_dev += 1`)
//   - Top-K (`1 <= K <= 64`, `0-ULP` exact shortlist)
//   - Analytical `min_p >= 0.001` cutoff (`0-ULP` exact survival set, proved in `CertifiedHead.lean`)
//   - Graph-safe device-flag overflow fallback (`suspect_count > 16384`)
//   - Planted-fault red controls (`fault_mode = 1..6`) for Gate 5 `compute-sanitizer` verification.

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
#include "leansonic_verified.cuh"

namespace nc_cert_head {

static constexpr int32_t kNcVocab        = leansonic::verified::kNcVocab1501;
static constexpr int32_t kNcDim          = leansonic::verified::kNcDim1501;
static constexpr int32_t kNcChVTiles16   = leansonic::verified::kNcChVTiles16_1501; // 262144 / 16
static constexpr int32_t kNcChN64        = leansonic::verified::kNcChN64_1501;      // 3072 / 64 (exact multiple of 8)
static constexpr int32_t kNcChNb16       = leansonic::verified::kNcChNb16_1501;     // 3072 / 16 (exact multiple of 32)
static constexpr int32_t kNcChMaxM       = leansonic::verified::kNcChMaxM1501;
static constexpr int32_t kNcChMaxSuspects = leansonic::verified::kNcChMaxSuspects1501;
static constexpr int32_t kNcChTopKMax    = leansonic::verified::kNcChTopKMax1501;

__device__ __forceinline__ float pos_inf() { return __uint_as_float(0x7F800000u); }
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }

__device__ __forceinline__ float add_ru(float a, float b) { return __fadd_ru(a, b); }
__device__ __forceinline__ float sub_rd(float a, float b) { return __fsub_rd(a, b); }
__device__ __forceinline__ float sub_ru(float a, float b) { return __fsub_ru(a, b); }
__device__ __forceinline__ float mul_rd(float a, float b) { return __fmul_rd(a, b); }
__device__ __forceinline__ float mul_ru(float a, float b) { return __fmul_ru(a, b); }
__device__ __forceinline__ float fma_ru(float a, float b, float c) { return __fmaf_ru(a, b, c); }

__device__ __forceinline__ float ptx_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sqrt_up_certified(float s) {
    if (!(s > 0.0f)) return 0.0f;
    if (!(s < 3.4e38f)) return pos_inf();
    float y;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(s));
    if (mul_rd(y, y) < s) {
        y = __uint_as_float(__float_as_uint(y) + 1u);
        if (mul_rd(y, y) < s) {
            y = __uint_as_float(__float_as_uint(y) + 2u);
        }
    }
    return y;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
#else
    auto dec = [](uint32_t b) -> uint32_t {
        uint32_t s = (b >> 7) & 1u;
        uint32_t e = (b >> 3) & 0xFu;
        uint32_t m = b & 7u;
        if (e == 0u && m == 0u) return s << 15;
        if (e == 0u) {
            int shift = 0;
            while ((m & 8u) == 0u) { m <<= 1; shift++; }
            uint32_t he = static_cast<uint32_t>(15 - 6 - shift);
            return (s << 15) | (he << 10) | ((m & 7u) << 7);
        }
        uint32_t he = e + 8u;
        return (s << 15) | (he << 10) | (m << 7);
    };
    return dec(pair & 0xFFu) | (dec((pair >> 8) & 0xFFu) << 16);
#endif
}

__device__ __forceinline__ float f16_to_f32(uint32_t h16) {
    float out;
    uint16_t h = static_cast<uint16_t>(h16 & 0xFFFFu);
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float nvfp4_e2m1_prmt_f32(uint32_t code) {
    static constexpr float kLut[16] = {
        leansonic::verified::kNcChE2M1Lut1501[0],  leansonic::verified::kNcChE2M1Lut1501[1],
        leansonic::verified::kNcChE2M1Lut1501[2],  leansonic::verified::kNcChE2M1Lut1501[3],
        leansonic::verified::kNcChE2M1Lut1501[4],  leansonic::verified::kNcChE2M1Lut1501[5],
        leansonic::verified::kNcChE2M1Lut1501[6],  leansonic::verified::kNcChE2M1Lut1501[7],
        leansonic::verified::kNcChE2M1Lut1501[8],  leansonic::verified::kNcChE2M1Lut1501[9],
        leansonic::verified::kNcChE2M1Lut1501[10], leansonic::verified::kNcChE2M1Lut1501[11],
        leansonic::verified::kNcChE2M1Lut1501[12], leansonic::verified::kNcChE2M1Lut1501[13],
        leansonic::verified::kNcChE2M1Lut1501[14], leansonic::verified::kNcChE2M1Lut1501[15]
    };
    return kLut[code & 15u];
}

__device__ __forceinline__ float ue4m3_to_f32(uint32_t b) {
    b &= 0x7Fu;
    if (b == 0u || b == 0x7Fu) return 0.0f;
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    return __uint_as_float((b + (120u << 3)) << 20);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_clamped(float x) {
    if (!(x > 0.0f)) return 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(pair) : "f"(x), "f"(0.0f));
    const uint32_t raw = static_cast<uint32_t>(pair & 0x7Fu);
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#else
    if (x >= 448.0f) return 0x7Eu;
    const uint32_t bits = __float_as_uint(x);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -6) {
        const float scaled = x * 512.0f;
        const uint32_t q = static_cast<uint32_t>(rintf(scaled));
        return static_cast<uint8_t>(q > 7u ? 8u : q);
    }
    const uint32_t round_bit = (mant >> 19) & 1u;
    const uint32_t sticky = (mant & 0x7FFFFu) != 0u ? 1u : 0u;
    uint32_t m3 = mant >> 20;
    uint32_t e4 = static_cast<uint32_t>(exp + 7);
    if (round_bit && (sticky || (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) { m3 = 0u; e4 += 1u; }
    }
    const uint32_t raw = (e4 << 3) | m3;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#endif
}

__device__ __forceinline__ uint32_t f32_to_e2m1_sw(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return sgn | m;
}

__device__ __forceinline__ uint2 pack_e2m1_sub16(const float (&x)[16], float inv) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t c0, c1;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c0) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
            : "=h"(c1) : "f"(x[j + 4] * inv), "f"(x[j + 12] * inv));
        w0 |= static_cast<uint32_t>(c0 & 0xFFu) << (8 * j);
        w1 |= static_cast<uint32_t>(c1 & 0xFFu) << (8 * j);
    }
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b0 = f32_to_e2m1_sw(x[j] * inv) | (f32_to_e2m1_sw(x[j + 8] * inv) << 4);
        const uint32_t b1 = f32_to_e2m1_sw(x[j + 4] * inv) | (f32_to_e2m1_sw(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

__device__ __forceinline__ float unpack_e2m1_elem(uint2 pk, int idx) {
    const int j = idx & 3;
    const uint32_t word = (idx & 4) ? pk.y : pk.x;
    const uint32_t byte_v = (word >> (8 * j)) & 0xFFu;
    const uint32_t code = (idx & 8) ? (byte_v >> 4) : (byte_v & 0xFu);
    return nvfp4_e2m1_prmt_f32(code);
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_ru(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = add_ru(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Exact same butterfly warp reduction order as `nc_warp_sum` in `nemochonk_sm120.cu`!
__device__ __forceinline__ float nc_warp_sum_exact(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    if (f != f) return 0u;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t pack_lex_key(float score, int32_t id) {
    const uint64_t hi = static_cast<uint64_t>(float_to_ord_u32(score));
    const uint64_t lo = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
    return (hi << 32) | lo;
}

__device__ __forceinline__ int32_t unpack_lex_id(uint64_t key) {
    if (key == 0ULL) return 0;
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&c)[4],
    uint4 wa,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb,
    const uint32_t* sm_x_stage_u32,
    const uint2* sm_x_sc_stage,
    int nt,
    int u,
    int lane) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    (void)sm_x_stage_u32; (void)sm_x_sc_stage; (void)nt; (void)u; (void)lane;
    constexpr unsigned short kId = leansonic::verified::kMmaZeroScaleIdx1501;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(wa.x), "r"(wa.y), "r"(wa.z), "r"(wa.w),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#else
    (void)b0; (void)b1; (void)sfb;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tc0 = nt * 8 + 2 * t;
    const int tc1 = tc0 + 1;
    const uint32_t sfa_r0 = __shfl_sync(0xFFFFFFFFu, sfa, 4 * g + 0);
    const uint32_t sfa_r1 = __shfl_sync(0xFFFFFFFFu, sfa, 4 * g + 1);
    const uint32_t sfb_c0 = (u == 0) ? sm_x_sc_stage[tc0].x : sm_x_sc_stage[tc0].y;
    const uint32_t sfb_c1 = (u == 0) ? sm_x_sc_stage[tc1].x : sm_x_sc_stage[tc1].y;
    const uint32_t* x0 = sm_x_stage_u32 + tc0 * 16 + u * 8;
    const uint32_t* x1 = sm_x_stage_u32 + tc1 * 16 + u * 8;

    uint32_t w_r0[8], w_r1[8];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        w_r0[sub]     = __shfl_sync(0xFFFFFFFFu, wa.x, 4 * g + sub);
        w_r1[sub]     = __shfl_sync(0xFFFFFFFFu, wa.y, 4 * g + sub);
        w_r0[4 + sub] = __shfl_sync(0xFFFFFFFFu, wa.z, 4 * g + sub);
        w_r1[4 + sub] = __shfl_sync(0xFFFFFFFFu, wa.w, 4 * g + sub);
    }

    auto dot64 = [&](const uint32_t (&wr)[8], const uint32_t* xr, uint32_t ws4, uint32_t xs4) -> float {
        float acc = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float ws = ue4m3_to_f32((ws4 >> (8 * sb)) & 0x7Fu);
            const float xs = ue4m3_to_f32((xs4 >> (8 * sb)) & 0x7Fu);
            const uint2 wpk = make_uint2(wr[2 * sb], wr[2 * sb + 1]);
            const uint2 xpk = make_uint2(xr[2 * sb], xr[2 * sb + 1]);
            float sub_s = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                sub_s += unpack_e2m1_elem(wpk, e) * unpack_e2m1_elem(xpk, e);
            }
            acc += sub_s * (ws * xs);
        }
        return acc;
    };
    c[0] += dot64(w_r0, x0, sfa_r0, sfb_c0);
    c[1] += dot64(w_r0, x1, sfa_r0, sfb_c1);
    c[2] += dot64(w_r1, x0, sfa_r1, sfb_c0);
    c[3] += dot64(w_r1, x1, sfa_r1, sfb_c1);
#endif
}

// Loads 16 weight elements of row `v`, sub-block `b16` (`16` cols) for BF16 (`head_mode=0`) or
// MXFP8 (`head_mode=1`, `E4M3 * UE8M0` per 32 elems), equilibrated by exact `2^{e_j}` `chan_scale`.
__device__ __forceinline__ void load_weight_sub16(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const float* __restrict__ chan_scale,
    int32_t v,
    int32_t b16,
    float (&w_mid)[16],
    float (&w_lo)[16],
    float (&w_hi)[16],
    float (&r_mag)[16]) {
    if (head_mode == 0) {
        const uint4* w4 = reinterpret_cast<const uint4*>(
            w_data + static_cast<size_t>(v) * (kNcDim * 2)) + b16 * 2;
        const uint4 u0 = w4[0];
        const uint4 u1 = w4[1];
        const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            w_mid[2 * w + 0] = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu));
            w_mid[2 * w + 1] = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16));
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(
            w_data + static_cast<size_t>(v) * kNcDim);
        const uint4 wv = w4[b16];
        const uint8_t sb = w_scale[static_cast<size_t>(v) * (kNcDim >> 5) + (b16 >> 1)];
        const float sc = (sb == 0u) ? 0.0f : __int_as_float(static_cast<int>(static_cast<uint32_t>(sb) << 23));
        const uint32_t h01 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const uint32_t h23 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x >> 16));
        const uint32_t h45 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const uint32_t h67 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y >> 16));
        const uint32_t h89 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const uint32_t hab = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z >> 16));
        const uint32_t hcd = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const uint32_t hef = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w >> 16));
        w_mid[0]  = f16_to_f32(h01 & 0xFFFFu) * sc; w_mid[1]  = f16_to_f32(h01 >> 16) * sc;
        w_mid[2]  = f16_to_f32(h23 & 0xFFFFu) * sc; w_mid[3]  = f16_to_f32(h23 >> 16) * sc;
        w_mid[4]  = f16_to_f32(h45 & 0xFFFFu) * sc; w_mid[5]  = f16_to_f32(h45 >> 16) * sc;
        w_mid[6]  = f16_to_f32(h67 & 0xFFFFu) * sc; w_mid[7]  = f16_to_f32(h67 >> 16) * sc;
        w_mid[8]  = f16_to_f32(h89 & 0xFFFFu) * sc; w_mid[9]  = f16_to_f32(h89 >> 16) * sc;
        w_mid[10] = f16_to_f32(hab & 0xFFFFu) * sc; w_mid[11] = f16_to_f32(hab >> 16) * sc;
        w_mid[12] = f16_to_f32(hcd & 0xFFFFu) * sc; w_mid[13] = f16_to_f32(hcd >> 16) * sc;
        w_mid[14] = f16_to_f32(hef & 0xFFFFu) * sc; w_mid[15] = f16_to_f32(hef >> 16) * sc;
    }

    const float* cs = chan_scale + b16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float f = w_mid[j];
        const float d = cs[j];
        const float a = mul_rd(f, d);
        const float b = mul_ru(f, d);
        w_lo[j] = (a < b) ? a : b;
        w_hi[j] = (a < b) ? b : a;
        w_mid[j] = __fmul_rn(f, d);
        r_mag[j] = fmaxf(fabsf(w_lo[j]), fabsf(w_hi[j]));
    }
}

// 100% 0-ULP bit-exact row dot product matching `nc_bf16_gemv` (`head_mode=0`) and
// `nc_mxfp8_gemv_batch_wshare` (`head_mode=1`) in `kernels/nemochonk_sm120.cu`!
__device__ __forceinline__ float eval_exact_row_warp(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    int32_t v,
    const uint4* __restrict__ sm_x_u4, // [384] BF16 pairs
    int lane) {
    float acc = 0.0f;
    if (head_mode == 0) {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_data + static_cast<size_t>(v) * (kNcDim * 2));
        for (int kv = lane; kv < 384; kv += 32) {
            const uint4 wv = w_row[kv];
            const uint4 xv = sm_x_u4[kv];
            acc = fmaf(__int_as_float(static_cast<int>(wv.x << 16)),         __int_as_float(static_cast<int>(xv.x << 16)),         acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.x & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.y << 16)),         __int_as_float(static_cast<int>(xv.y << 16)),         acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.y & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.z << 16)),         __int_as_float(static_cast<int>(xv.z << 16)),         acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.z & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.w << 16)),         __int_as_float(static_cast<int>(xv.w << 16)),         acc);
            acc = fmaf(__int_as_float(static_cast<int>(wv.w & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), acc);
        }
    } else {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_data + static_cast<size_t>(v) * kNcDim);
        const uint8_t* s_row = w_scale + static_cast<size_t>(v) * (kNcDim >> 5);
        for (int ci = lane; ci < 192; ci += 32) {
            const uint4 wv = w_row[ci];
            const uint8_t sb = s_row[ci >> 1];
            const float sc = (sb == 0u) ? 0.0f : __int_as_float(static_cast<int>(static_cast<uint32_t>(sb) << 23));
            const uint32_t h01 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x & 0xFFFFu));
            const uint32_t h23 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x >> 16));
            const uint32_t h45 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y & 0xFFFFu));
            const uint32_t h67 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y >> 16));
            const uint32_t h89 = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z & 0xFFFFu));
            const uint32_t hab = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z >> 16));
            const uint32_t hcd = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w & 0xFFFFu));
            const uint32_t hef = e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w >> 16));
            const uint4 xa = sm_x_u4[ci * 2];
            const uint4 xb = sm_x_u4[ci * 2 + 1];
            acc = fmaf(f16_to_f32(h01 & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xa.x << 16)),         acc);
            acc = fmaf(f16_to_f32(h01 >> 16) * sc,     __int_as_float(static_cast<int>(xa.x & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(h23 & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xa.y << 16)),         acc);
            acc = fmaf(f16_to_f32(h23 >> 16) * sc,     __int_as_float(static_cast<int>(xa.y & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(h45 & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xa.z << 16)),         acc);
            acc = fmaf(f16_to_f32(h45 >> 16) * sc,     __int_as_float(static_cast<int>(xa.z & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(h67 & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xa.w << 16)),         acc);
            acc = fmaf(f16_to_f32(h67 >> 16) * sc,     __int_as_float(static_cast<int>(xa.w & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(h89 & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xb.x << 16)),         acc);
            acc = fmaf(f16_to_f32(h89 >> 16) * sc,     __int_as_float(static_cast<int>(xb.x & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(hab & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xb.y << 16)),         acc);
            acc = fmaf(f16_to_f32(hab >> 16) * sc,     __int_as_float(static_cast<int>(xb.y & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(hcd & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xb.z << 16)),         acc);
            acc = fmaf(f16_to_f32(hcd >> 16) * sc,     __int_as_float(static_cast<int>(xb.z & 0xFFFF0000u)), acc);
            acc = fmaf(f16_to_f32(hef & 0xFFFFu) * sc, __int_as_float(static_cast<int>(xb.w << 16)),         acc);
            acc = fmaf(f16_to_f32(hef >> 16) * sc,     __int_as_float(static_cast<int>(xb.w & 0xFFFF0000u)), acc);
        }
    }
    return nc_warp_sum_exact(acc);
}

} // namespace nc_cert_head

// ============================================================================
// CH1. Load-Time GPU Calibration (`[262144, 3072]` BF16/MXFP8 -> pre-swizzled NVFP4 + `(B_v, P_v)`).
// Grid: `(16384, 1)`, Block: `256` (`8` warps = `16` rows/CTA).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 1) nc_cert_head_calibrate_nvfp4(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const float* __restrict__ chan_scale,
    uint4* __restrict__ out_proxy_w_u128,
    uint32_t* __restrict__ out_proxy_sc_u32,
    float* __restrict__ out_row_scale,
    float2* __restrict__ out_bounds,
    int32_t fault_mode) {
    using namespace nc_cert_head;
    __shared__ uint2 sm_raw[16][32];  // 4,096 B
    __shared__ uint32_t sm_sc[16][8]; //   512 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile16 = static_cast<int>(blockIdx.x);

    if (fault_mode == 1 && tile16 == 0) {
        if (tid == 0) out_row_scale[kNcVocab + 16384] = 1.0f;
        return;
    }
    if (tile16 >= kNcChVTiles16) return;

    float row_sc_pair[2] = {0.0f, 0.0f};
    float inv_g_pair[2] = {0.0f, 0.0f};
    float err_sq[2] = {0.0f, 0.0f};
    float proxy_sq[2] = {0.0f, 0.0f};
    float r_sq[2] = {0.0f, 0.0f};
    bool bad_row[2] = {false, false};

    #pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
        const int r = warp_id * 2 + sub_r;
        const int v = tile16 * 16 + r;
        float amax = 0.0f;
        for (int b16 = lane; b16 < kNcChNb16; b16 += 32) {
            float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
            load_weight_sub16(w_data, w_scale, head_mode, chan_scale, v, b16, w_mid, w_lo, w_hi, r_mag);
            #pragma unroll
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(w_mid[j]));
        }
        amax = warp_max(amax);
        if (!(amax < 3.4e38f)) {
            bad_row[sub_r] = true;
        } else {
            const float g = amax * (1.0f / 2688.0f);
            row_sc_pair[sub_r] = g;
            inv_g_pair[sub_r] = (g > 0.0f) ? ptx_rcp(g) : 0.0f;
        }
        if (lane == 0) out_row_scale[v] = row_sc_pair[sub_r];
    }

    for (int ks_base = 0; ks_base < kNcChN64; ks_base += 8) {
        #pragma unroll
        for (int sub_r = 0; sub_r < 2; ++sub_r) {
            const int r = warp_id * 2 + sub_r;
            const int v = tile16 * 16 + r;
            uint2 best_pk = make_uint2(0u, 0u);
            uint32_t best_sb = 0u;

            if (!bad_row[sub_r]) {
                const int b16 = ks_base * 4 + lane;
                float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
                load_weight_sub16(w_data, w_scale, head_mode, chan_scale, v, b16, w_mid, w_lo, w_hi, r_mag);
                float bm = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    bm = fmaxf(bm, fabsf(w_mid[j]));
                    r_sq[sub_r] = fma_ru(r_mag[j], r_mag[j], r_sq[sub_r]);
                }
                const float g_row = row_sc_pair[sub_r];
                const uint8_t sb_center = f32_to_ue4m3_clamped(bm * inv_g_pair[sub_r] * (1.0f / 6.0f));
                float best_mse = pos_inf();

                #pragma unroll
                for (int delta = -2; delta <= 2; ++delta) {
                    int cand_i = static_cast<int>(sb_center) + delta;
                    if (cand_i < 0) cand_i = 0;
                    if (cand_i > 0x7E) cand_i = 0x7E;
                    const uint32_t cand_sb = static_cast<uint32_t>(cand_i);
                    const float sd = ue4m3_to_f32(cand_sb) * g_row;
                    const float inv_sd = (sd > 0.0f) ? ptx_rcp(sd) : 0.0f;
                    const uint2 pk = pack_e2m1_sub16(w_mid, inv_sd);
                    float mse = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float diff = w_mid[j] - unpack_e2m1_elem(pk, j) * sd;
                        mse = fmaf(diff, diff, mse);
                    }
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_pk = pk;
                        best_sb = cand_sb;
                    }
                }

                const float ws_exact = ue4m3_to_f32(best_sb);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float prod_exact = unpack_e2m1_elem(best_pk, j) * ws_exact;
                    const float wh_a = mul_rd(prod_exact, g_row);
                    const float wh_b = mul_ru(prod_exact, g_row);
                    const float wh_lo = (wh_a < wh_b) ? wh_a : wh_b;
                    const float wh_hi = (wh_a < wh_b) ? wh_b : wh_a;
                    const float wh_mag = fmaxf(fabsf(wh_lo), fabsf(wh_hi));
                    proxy_sq[sub_r] = fma_ru(wh_mag, wh_mag, proxy_sq[sub_r]);

                    const float d_lo = sub_rd(w_lo[j], wh_hi);
                    const float d_hi = sub_ru(w_hi[j], wh_lo);
                    const float abs_d = fmaxf(fabsf(d_lo), fabsf(d_hi));
                    err_sq[sub_r] = fma_ru(abs_d, abs_d, err_sq[sub_r]);
                }
            }

            sm_raw[r][lane] = best_pk;
            uint32_t packed_sc = best_sb | (__shfl_xor_sync(0xFFFFFFFFu, best_sb, 1) << 8);
            packed_sc |= __shfl_xor_sync(0xFFFFFFFFu, packed_sc, 2) << 16;
            if ((lane & 3) == 0) sm_sc[r][lane >> 2] = packed_sc;
        }
        __syncthreads();

        const int ks64 = ks_base + warp_id;
        const int g = lane >> 2;
        const int t = lane & 3;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_raw[g][warp_id * 4]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm_raw[g + 8][warp_id * 4]);
        const size_t base_idx = static_cast<size_t>(tile16) * kNcChN64 + ks64;
        out_proxy_w_u128[base_idx * 32u + lane] = make_uint4(p0[t], p1[t], p0[4 + t], p1[4 + t]);
        if (lane < 16) out_proxy_sc_u32[base_idx * 16u + lane] = sm_sc[lane][warp_id];
        __syncthreads();
    }

    #pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
        const int r = warp_id * 2 + sub_r;
        const int v = tile16 * 16 + r;
        const float e_tot = warp_sum_ru(err_sq[sub_r]);
        const float p_tot = warp_sum_ru(proxy_sq[sub_r]);
        const float r_tot = warp_sum_ru(r_sq[sub_r]);
        if (lane == 0) {
            if (bad_row[sub_r]) {
                out_bounds[v] = make_float2(pos_inf(), pos_inf());
            } else {
                const float err_norm = sqrt_up_certified(e_tot);
                const float P_v = sqrt_up_certified(p_tot);
                const float R_v = sqrt_up_certified(r_tot);
                const float round_margin = fma_ru(1.1444092e-5f, R_v, mul_ru(9.1552734e-5f, P_v));
                const float B_v = add_ru(err_norm, round_margin);
                out_bounds[v] = make_float2(B_v, P_v);
            }
        }
    }
}

// ============================================================================
// CH2. Stage 0: 2-Term NVFP4 Activation Quantization from BF16 `x_buf` + Certified `(nu, delta)`.
// Grid: `(M, 1)`, Block: `256` (`192` active threads for `3072 / 16 = 192` sub-blocks).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) nc_cert_head_prep_act_nvfp4(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ inv_chan_scale,
    uint2* __restrict__ out_x_codes_u64,
    uint2* __restrict__ out_x_sc_u64,
    float* __restrict__ out_x_gs,
    float2* __restrict__ out_nu_delta,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t* __restrict__ suspect_count,
    int32_t* __restrict__ retired_ctas,
    int32_t M,
    int32_t fault_mode) {
    using namespace nc_cert_head;
    __shared__ float sm_wmax[8];
    __shared__ float sm_nu[8];
    __shared__ float sm_dl[8];
    __shared__ float sm_gtok[2];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 2 && m == 0) {
        if (tid == 0) out_x_gs[M + 16384] = 1.0f;
        return;
    }

    if (tid == 0) {
        proxy_best_u64[m] = 0ULL;
        suspect_count[m] = 0;
        retired_ctas[m] = 0;
    }

    float xp[16];
    float bm = 0.0f;
    if (tid < kNcChNb16) {
        const float* ics = inv_chan_scale + tid * 16;
        const uint4* x4 = reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m) * kNcDim) + tid * 2;
        const uint4 u0 = x4[0];
        const uint4 u1 = x4[1];
        const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f0 = bf16_to_f32(static_cast<uint16_t>(words[w] & 0xFFFFu)) * ics[2 * w + 0];
            const float f1 = bf16_to_f32(static_cast<uint16_t>(words[w] >> 16)) * ics[2 * w + 1];
            xp[2 * w + 0] = f0;
            xp[2 * w + 1] = f1;
            bm = fmaxf(bm, fmaxf(fabsf(f0), fabsf(f1)));
        }
    }

    const float wmax = warp_max(bm);
    if (lane == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float amax = (lane < 8) ? sm_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            const bool finite_ok = (amax >= 0.0f) && (amax < 3.4e38f);
            const float g_tok = finite_ok ? (amax * (1.0f / 2688.0f)) : 0.0f;
            out_x_gs[m] = g_tok;
            sm_gtok[0] = finite_ok ? g_tok : -1.0f;
            sm_gtok[1] = (g_tok > 0.0f) ? ptx_rcp(g_tok) : 0.0f;
        }
    }
    __syncthreads();

    const float g_flag = sm_gtok[0];
    const float g_tok = (g_flag >= 0.0f) ? g_flag : 0.0f;
    const float inv_g = sm_gtok[1];

    uint32_t sb0_u = 0u;
    uint32_t sb1_u = 0u;
    float nu_sq = 0.0f;
    float dl_sq = 0.0f;

    if (tid < kNcChNb16) {
        const uint8_t sb0 = f32_to_ue4m3_clamped(bm * inv_g * (1.0f / 6.0f));
        const float u0_exact = ue4m3_to_f32(sb0);
        const float sd0 = u0_exact * g_tok;
        const float inv0 = (sd0 > 0.0f) ? ptx_rcp(sd0) : 0.0f;
        const uint2 w0 = pack_e2m1_sub16(xp, inv0);

        float rem[16];
        float m2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            rem[j] = xp[j] - unpack_e2m1_elem(w0, j) * sd0;
            m2 = fmaxf(m2, fabsf(rem[j]));
        }

        const uint8_t sb1 = f32_to_ue4m3_clamped(m2 * inv_g * (1.0f / 6.0f));
        const float u1_exact = ue4m3_to_f32(sb1);
        const float sd1 = u1_exact * g_tok;
        const float inv1 = (sd1 > 0.0f) ? ptx_rcp(sd1) : 0.0f;
        const uint2 w1 = pack_e2m1_sub16(rem, inv1);

        uint2* row_codes = out_x_codes_u64 + static_cast<size_t>(m) * (2 * kNcChNb16);
        const int ks64 = tid >> 2;
        const int sub4 = tid & 3;
        row_codes[(2 * ks64) * 4 + sub4] = w0;
        row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;
        sb0_u = sb0;
        sb1_u = sb1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p0_ex = unpack_e2m1_elem(w0, j) * u0_exact;
            const float p1_ex = unpack_e2m1_elem(w1, j) * u1_exact;
            const float t0_a = mul_rd(p0_ex, g_tok), t0_b = mul_ru(p0_ex, g_tok);
            const float t1_a = mul_rd(p1_ex, g_tok), t1_b = mul_ru(p1_ex, g_tok);
            const float t0_lo = (t0_a < t0_b) ? t0_a : t0_b;
            const float t0_hi = (t0_a < t0_b) ? t0_b : t0_a;
            const float t1_lo = (t1_a < t1_b) ? t1_a : t1_b;
            const float t1_hi = (t1_a < t1_b) ? t1_b : t1_a;

            const float tilde_lo = sub_rd(t0_lo, -t1_lo);
            const float tilde_hi = add_ru(t0_hi, t1_hi);
            const float err_lo = sub_rd(xp[j], tilde_hi);
            const float err_hi = sub_ru(xp[j], tilde_lo);
            const float abs_err = fmaxf(fabsf(err_lo), fabsf(err_hi));
            dl_sq = fma_ru(abs_err, abs_err, dl_sq);

            const float abs_x = fabsf(xp[j]);
            const float abs_t = add_ru(fmaxf(fabsf(t0_lo), fabsf(t0_hi)),
                                       fmaxf(fabsf(t1_lo), fabsf(t1_hi)));
            const float mag = fmaxf(abs_x, abs_t);
            nu_sq = fma_ru(mag, mag, nu_sq);
        }
    }

    uint32_t pk0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
    pk0 |= __shfl_xor_sync(0xFFFFFFFFu, pk0, 2) << 16;
    uint32_t pk1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
    pk1 |= __shfl_xor_sync(0xFFFFFFFFu, pk1, 2) << 16;
    if (tid < kNcChNb16 && (lane & 3) == 0) {
        out_x_sc_u64[static_cast<size_t>(m) * kNcChN64 + (tid >> 2)] = make_uint2(pk0, pk1);
    }

    nu_sq = warp_sum_ru(nu_sq);
    dl_sq = warp_sum_ru(dl_sq);
    if (lane == 0) {
        sm_nu[warp_id] = nu_sq;
        sm_dl[warp_id] = dl_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t_nu = (lane < 8) ? sm_nu[lane] : 0.0f;
        float t_dl = (lane < 8) ? sm_dl[lane] : 0.0f;
        t_nu = warp_sum_ru(t_nu);
        t_dl = warp_sum_ru(t_dl);
        if (lane == 0) {
            if (g_flag < 0.0f) {
                out_nu_delta[m] = make_float2(pos_inf(), pos_inf());
            } else {
                out_nu_delta[m] = make_float2(sqrt_up_certified(t_nu), sqrt_up_certified(t_dl));
            }
        }
    }
}

// ============================================================================
// CH3. Stage 1: `mxf4nvf4.m16n8k64` Tensor Core Proxy Scan (`262,144` rows × `M <= 16`).
// Grid: `(2048, 1)`, Block: `256` (`8` warps = `128` rows/CTA -> `2048 * 128 = 262,144`).
// SMEM: `10,304 B` (`5` CTAs/SM inside 64 KiB carveout).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 5) nc_cert_head_proxy_scan_mxf4(
    const uint4* __restrict__ proxy_w_u128,
    const uint32_t* __restrict__ proxy_sc_u32,
    const float* __restrict__ row_scale,
    const uint2* __restrict__ x_codes_u64,
    const uint2* __restrict__ x_sc_u64,
    const float* __restrict__ x_gs,
    float* __restrict__ out_hat_d,
    uint64_t* __restrict__ proxy_best_u64,
    int32_t M,
    int32_t fault_mode) {
    using namespace nc_cert_head;
    __shared__ uint32_t sm_x_codes[8][16][16]; // 8,192 B
    __shared__ uint2 sm_x_sc[8][16];           // 1,024 B
    __shared__ float sm_x_gs[16];              //    64 B
    __shared__ uint64_t sm_best[16][8];        // 1,024 B -> Total 10,304 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    const int tile16 = static_cast<int>(blockIdx.x) * 8 + warp_id;
    constexpr int x_row_u128 = leansonic::verified::kNcChXRowU128_1501;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[static_cast<size_t>(kNcChMaxM) * kNcVocab + 16384u] = 1.0f;
        return;
    }

    if (tid < 16) sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 256) sm_best[idx >> 3][idx & 7] = 0ULL;
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint4* w_tile = (tile16 < kNcChVTiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * kNcChN64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < kNcChVTiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * kNcChN64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);

    for (int ks_base = 0; ks_base < kNcChN64; ks_base += 8) {
        for (int idx = tid; idx < 8 * 16 * 4; idx += 256) {
            const int st = idx >> 6;
            const int tok = (idx >> 2) & 15;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        if (tid < 8 * 16) {
            const int st = tid >> 4;
            const int tok = tid & 15;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * kNcChN64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < kNcChVTiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            #pragma unroll
            for (int st = 0; st < 8; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < 8) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                {
                    const int tok_row = g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[0], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 0, u, lane);
                    }
                }
                if (M > 8) {
                    const int tok_row = 8 + g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        mma_nvfp4_m16n8k64(
                            acc[1], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 1, u, lane);
                    }
                }

                wa_cur = wa_nxt;
                wsfa_cur = wsfa_nxt;
            }
        }
        __syncthreads();
    }

    if (tile16 < kNcChVTiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = row_scale[v0];
        const float rs1 = row_scale[v1];

        const int nt_lim = (M > 8) ? 2 : 1;
        for (int nt = 0; nt < nt_lim; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = nt * 8 + 2 * t + c;
                uint64_t lane_key = 0ULL;
                if (tok < M) {
                    const float xgs = sm_x_gs[tok];
                    float* dst_row = out_hat_d + static_cast<size_t>(tok) * kNcVocab;
                    const float d0 = acc[nt][c] * (rs0 * xgs);
                    dst_row[v0] = d0;
                    const uint64_t k0 = pack_lex_key(d0, v0);
                    if (k0 > lane_key) lane_key = k0;

                    const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                    dst_row[v1] = d1;
                    const uint64_t k1 = pack_lex_key(d1, v1);
                    if (k1 > lane_key) lane_key = k1;
                }
                #pragma unroll
                for (int mask = 16; mask >= 4; mask >>= 1) {
                    const uint64_t other = shfl_xor_u64(lane_key, mask);
                    if (other > lane_key) lane_key = other;
                }
                if (g == 0 && tok < M) sm_best[tok][warp_id] = lane_key;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < M) {
        uint64_t best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint64_t k = sm_best[lane][w];
            if (k > best) best = k;
        }
        if (best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&proxy_best_u64[lane]),
                      static_cast<unsigned long long>(best));
        }
    }
}

// ============================================================================
// CH4. Stage 2: Exact Seed Cutoff (`mode_flag = 0` Greedy, `mode_flag = 2` Analytical `min_p`).
// Grid: `(1, M)`, Block: `256`. SMEM: `6,216 B`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) nc_cert_head_seed_cutoff(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const uint16_t* __restrict__ x_bf16,
    const uint64_t* __restrict__ proxy_best_u64,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    uint64_t* __restrict__ out_final_best_u64,
    int32_t mode_flag,
    float min_p_gap_ru,
    int32_t fault_mode) {
    using namespace nc_cert_head;
    __shared__ uint4 sm_x_u4[384]; // 6,144 B
    __shared__ uint64_t sm_keys[9];

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 4 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    const uint4* src_x4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * kNcDim);
    sm_x_u4[tid] = src_x4[tid];
    if (tid + 256 < 384) sm_x_u4[tid + 256] = src_x4[tid + 256];
    __syncthreads();

    const int32_t hat_v_raw = unpack_lex_id(proxy_best_u64[m]);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= kNcVocab) ? (kNcVocab - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > kNcVocab) seed_base = kNcVocab - 8;

    if (warp_id == 0) {
        const float s0 = eval_exact_row_warp(w_data, w_scale, head_mode, 0, sm_x_u4, lane);
        if (lane == 0) {
            sm_keys[0] = (s0 == s0) ? pack_lex_key(s0, 0) : pack_lex_key(-1.0e30f, 0);
        }
    }
    const int32_t cand_v = seed_base + warp_id;
    const float sc = eval_exact_row_warp(w_data, w_scale, head_mode, cand_v, sm_x_u4, lane);
    if (lane == 0) sm_keys[1 + warp_id] = pack_lex_key(sc, cand_v);
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = sm_keys[0];
        #pragma unroll
        for (int i = 1; i < 9; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;
        const float s_star = ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
        if (!(s_star == s_star) || s_star <= -1.0e29f) {
            out_tau[m] = neg_inf();
        } else if (mode_flag == 2) {
            // Lean 4 `min_p_outward_cutoff_sound`: round threshold DOWN so U(v) < tau => z_v < z_max - Δ.
            out_tau[m] = sub_rd(s_star, min_p_gap_ru);
        } else {
            out_tau[m] = s_star;
        }
    }
}

// ============================================================================
// CH4b. Stage 2 (Top-K, `1 <= K <= 64`): Select top-K distinct proxy seed rows -> exact `tau_K`.
// Grid: `(1, M)`, Block: `256`. SMEM: `8,704 B`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) nc_cert_head_topk_seed_cutoff(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ hat_d_buf,
    int32_t* __restrict__ out_seed_base,
    float* __restrict__ out_tau,
    int32_t top_k) {
    using namespace nc_cert_head;
    __shared__ uint4 sm_x_u4[384];      // 6,144 B
    __shared__ uint64_t sm_cand[256];   // 2,048 B
    __shared__ int32_t sm_seeds[64];    //   256 B
    __shared__ float sm_scores[64];     //   256 B -> Total 8,704 B

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_clamped = (top_k < 1) ? 1 : ((top_k > kNcChTopKMax) ? kNcChTopKMax : top_k);

    const uint4* src_x4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * kNcDim);
    sm_x_u4[tid] = src_x4[tid];
    if (tid + 256 < 384) sm_x_u4[tid + 256] = src_x4[tid + 256];

    // Each thread scans 1,024 rows (`256 * 1024 = 262,144`) to produce 256 distinct high-proxy candidates.
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kNcVocab;
    uint64_t local_best = 0ULL;
    for (int v = tid; v < kNcVocab; v += 256) {
        const uint64_t key = pack_lex_key(hat_row[v], v);
        if (key > local_best) local_best = key;
    }
    sm_cand[tid] = local_best;
    __syncthreads();

    if (tid == 0) {
        for (int s = 0; s < k_clamped; ++s) {
            int best_idx = s;
            uint64_t best_key = sm_cand[s];
            for (int j = s + 1; j < 256; ++j) {
                if (sm_cand[j] > best_key) {
                    best_key = sm_cand[j];
                    best_idx = j;
                }
            }
            const uint64_t tmp = sm_cand[s];
            sm_cand[s] = sm_cand[best_idx];
            sm_cand[best_idx] = tmp;
            sm_seeds[s] = unpack_lex_id(best_key);
        }
    }
    __syncthreads();

    for (int s = warp_id; s < k_clamped; s += 8) {
        const int32_t v = sm_seeds[s];
        const float sc = eval_exact_row_warp(w_data, w_scale, head_mode, v, sm_x_u4, lane);
        if (lane == 0) sm_scores[s] = sc;
    }
    __syncthreads();

    if (tid == 0) {
        float min_sc = pos_inf();
        for (int s = 0; s < k_clamped; ++s) {
            const float sc = sm_scores[s];
            if (!(sc == sc)) {
                min_sc = neg_inf();
                break;
            }
            if (sc < min_sc) min_sc = sc;
        }
        out_seed_base[m] = -16; // Keep all seeds in prune_ballot shortlist
        out_tau[m] = (min_sc <= -1.0e29f || !(min_sc < 3.4e38f)) ? neg_inf() : min_sc;
    }
}

// ============================================================================
// CH5. Stage 3: Outward-Rounded Cauchy-Schwarz Ballot Prune (`0 B` SMEM).
// Grid: `(256, M)`, Block: `256` (`256 * 1024 = 262,144` exact).
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 6) nc_cert_head_prune_ballot(
    const float* __restrict__ hat_d_buf,
    const float2* __restrict__ bounds,
    const float2* __restrict__ nu_delta,
    const float* __restrict__ tau_buf,
    const int32_t* __restrict__ seed_base,
    int32_t* __restrict__ suspect_rows,
    int32_t* __restrict__ suspect_count,
    int32_t keep_seeds,
    int32_t fault_mode,
    int32_t max_suspects) {
    using namespace nc_cert_head;

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int32_t eff_cap = (max_suspects >= kNcChMaxSuspects && max_suspects <= kNcVocab && gridDim.y == 1)
        ? max_suspects
        : kNcChMaxSuspects;

    if (fault_mode == 5 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * kNcVocab;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kNcChMaxSuspects;
    const int base_v = static_cast<int>(blockIdx.x) * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < kNcVocab && (keep_seeds != 0 || (v != 0 && !(v >= sb && v < sb + 8)))) {
            const float hat_d = hat_row[v];
            const float2 bp = bounds[v];
            const float err = add_ru(fma_ru(nu_m, bp.x, mul_ru(dl_m, bp.y)), 1.0e-5f);
            const float U = add_ru(hat_d, err);
            keep = !(U < tau);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int out_base = 0;
            if (lane == leader) {
                out_base = atomicAdd(&suspect_count[m], __popc(mask));
            }
            out_base = __shfl_sync(0xFFFFFFFFu, out_base, leader);
            if (keep) {
                const int slot = out_base + __popc(mask & ((1u << lane) - 1u));
                if (slot < static_cast<int>(eff_cap)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// ============================================================================
// CH6. Stage 4 (Greedy `K = 1`): Exact Suspect Verification + Graph-Safe Overflow Fallback.
// Grid: `(32, M)`, Block: `256` (`256` warps/token). SMEM: `6,208 B`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) nc_cert_head_exact_verify_greedy(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ suspect_rows,
    const int32_t* __restrict__ suspect_count,
    uint64_t* __restrict__ final_best_u64,
    int32_t* __restrict__ retired_ctas,
    uint32_t* __restrict__ out_tokens,
    int32_t* __restrict__ d_pos_dev,
    int32_t fault_mode,
    int32_t max_suspects) {
    using namespace nc_cert_head;
    __shared__ uint4 sm_x_u4[384];      // 6,144 B
    __shared__ uint64_t sm_warp_best[8]; //    64 B

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int32_t eff_cap = (max_suspects >= kNcChMaxSuspects && max_suspects <= kNcVocab && gridDim.y == 1)
        ? max_suspects
        : kNcChMaxSuspects;

    if (fault_mode == 6 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) out_tokens[16384] = 0u;
        return;
    }

    const bool force_full = (fault_mode == 7);
    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (force_full || cnt > 0) {
        const uint4* src_x4 = reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m) * kNcDim);
        sm_x_u4[tid] = src_x4[tid];
        if (tid + 256 < 384) sm_x_u4[tid + 256] = src_x4[tid + 256];
        __syncthreads();

        if (!force_full && cnt <= eff_cap) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kNcChMaxSuspects;
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < kNcVocab) {
                    const float sc = eval_exact_row_warp(w_data, w_scale, head_mode, v, sm_x_u4, lane);
                    const uint64_t key = pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            // CUDA-Graph-safe full-vocab overflow fallback!
            for (int32_t v = global_warp; v < kNcVocab; v += total_warps) {
                const float sc = eval_exact_row_warp(w_data, w_scale, head_mode, v, sm_x_u4, lane);
                const uint64_t key = pack_lex_key(sc, v);
                if (key > warp_best) warp_best = key;
            }
        }
    }

    if (lane == 0) sm_warp_best[warp_id] = warp_best;
    __syncthreads();

    if (tid == 0) {
        uint64_t cta_best = 0ULL;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_warp_best[w] > cta_best) cta_best = sm_warp_best[w];
        }
        if (cta_best != 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&final_best_u64[m]),
                      static_cast<unsigned long long>(cta_best));
        }
        __threadfence();
        const int prev = atomicAdd(&retired_ctas[m], 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const uint64_t win_key = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long*>(&final_best_u64[m]), 0ULL));
            out_tokens[m] = static_cast<uint32_t>(unpack_lex_id(win_key));
            if (m == 0 && d_pos_dev != nullptr) {
                *d_pos_dev = *d_pos_dev + 1;
            }
        }
    }
}

// ============================================================================
// CH6b. Stage 4 (Top-K & Analytical `min_p`): Exact Score Materialization for Suspect Shortlist.
// Grid: `(32, M)`, Block: `256`. Writes exact `(score, id)` for every suspect when `cnt <= 16384`.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) nc_cert_head_exact_verify_shortlist(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    int32_t head_mode,
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ suspect_rows,
    const int32_t* __restrict__ suspect_count,
    float* __restrict__ out_scores) {
    using namespace nc_cert_head;
    __shared__ uint4 sm_x_u4[384]; // 6,144 B

    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp_id;

    const int32_t cnt = suspect_count[m];
    if (cnt <= 0 || cnt > kNcChMaxSuspects) return;

    const uint4* src_x4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<size_t>(m) * kNcDim);
    sm_x_u4[tid] = src_x4[tid];
    if (tid + 256 < 384) sm_x_u4[tid + 256] = src_x4[tid + 256];
    __syncthreads();

    const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kNcChMaxSuspects;
    float* dst_sc = out_scores + static_cast<size_t>(m) * kNcChMaxSuspects;
    for (int idx = global_warp; idx < cnt; idx += total_warps) {
        const int32_t v = sus[idx];
        const float sc = (v >= 0 && v < kNcVocab)
            ? eval_exact_row_warp(w_data, w_scale, head_mode, v, sm_x_u4, lane)
            : neg_inf();
        if (lane == 0) dst_sc[idx] = sc;
    }
}
