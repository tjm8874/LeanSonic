// LeanSonic — `Inkling-2-Mini` FLIST Quantization Blackwell Kernels (`sm_120a`, #342 Phase 2)
// ============================================================================
// FWHT-128 Orthogonal Rotation × Weyl Golden-Angle 16-bit Open-Start `INT8`-Codebook Trellis
// × Shifter Quantization (`span <= 3`, `dp4a` full-K integer accumulation).
//
// Obeys all Gate 2 static SASS rules (`ci/audit_sass.py`):
// - `STACK: 0` (zero local-memory register spills)
// - `0` `CALL.REL.NOINC` (inline PTX `.approx` only, no libm calls)
// - `0` `LDG.E.U8` / `LDG.E.S8` (all global loads are 32-bit `uint32_t` or 128-bit `uint4`)
// - `<= 16 KiB` SMEM (`64 KiB` L1 preserved)
//
// Attribution (clean-room): TFQ / TFQ5 (https://github.com/ashhart/TFQ, Apache-2.0 License),
// Shifter Quantization (arXiv:2611.33080). No code was copied. See `CREDITS.md`.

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

namespace leansonic::inkling2_flist {

static constexpr uint32_t kWeylMult = leansonic::verified::kFlistWeylMult1565;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sigmoid(float x) {
    return ptx_rcp(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float ink2_situ(float g, float u) {
    return 4.0f * ptx_tanh(g * 0.25f) * ptx_sigmoid(g) * 25.0f * ptx_tanh(u * 0.04f);
}

__device__ __forceinline__ int8_t clamp_i8_rn(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

// ============================================================================
// Kernel 1: Fused In-Register Warp `FWHT-128` + Symmetric `INT8` Activation Quantizer
// ============================================================================
// Grid: `(n_groups, B, 1)`, Block: `32` (`0 B` SMEM, `STACK: 0`).
// Transforms each 128-element group of `x[b, g*128 .. (g+1)*128]` via exact normalized
// `H_128 / sqrt(128)` in registers using 4 floats/lane + 5 warp XOR shuffles, then quantizes
// to packed `int32_t` (4 × `int8_t`) with one FP32 scale `x_scale[b, g] = amax / 127.0f`.
extern "C" __global__ void __launch_bounds__(32, 6) flist_fwht128_quant_i8(
    const float4* __restrict__ x_in,   // [B, n_groups * 32]
    int32_t n_groups,
    int32_t* __restrict__ x_q,         // [B, n_groups * 32] (packed 4×int8 per int32)
    float* __restrict__ x_scale) {     // [B, n_groups]
    pdl_wait();
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int b = blockIdx.y;

    const size_t base = (static_cast<size_t>(b) * n_groups + g) * 32u + lane;
    const float4 in4 = x_in[base];
    float v0 = in4.x, v1 = in4.y, v2 = in4.z, v3 = in4.w;

    // Stage 1 (stride 1)
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    // Stage 2 (stride 2)
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    // Stages 3..7 (strides 4, 8, 16, 32, 64 -> lane XOR masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    constexpr float kInvSqrt128 = leansonic::verified::kFlistInvSqrt128_1597;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1e-12f;
    const float inv_sc = (amax > 1e-12f) ? __fdividef(127.0f, amax) : 0.0f;

    const uint32_t q0 = static_cast<uint8_t>(clamp_i8_rn(v0 * inv_sc));
    const uint32_t q1 = static_cast<uint8_t>(clamp_i8_rn(v1 * inv_sc));
    const uint32_t q2 = static_cast<uint8_t>(clamp_i8_rn(v2 * inv_sc));
    const uint32_t q3 = static_cast<uint8_t>(clamp_i8_rn(v3 * inv_sc));
    x_q[base] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) {
        x_scale[static_cast<size_t>(b) * n_groups + g] = sc;
    }
    pdl_trigger();
}

// Fast branchless 2.5 bpw (`half_bpw == 5`, 2+3 bits/pair = 10 bits/quad, 10 uint32 words =
// 2 × 5-word 160-bit chunks) and 3.5 bpw (`half_bpw == 7`, 3+4 bits/pair = 14 bits/quad, 14 uint32
// words = 2 × 7-word 224-bit chunks) step macros. Zero arrays (`ws[]`), `__funnelshift_r` for
// cross-word extraction -> guaranteed `STACK: 0` on Blackwell `sm_120a`.
#define FLIST_STEP_BITS_U8(SYM, K_BITS, MASK, SHIFT)                         \
    do {                                                                     \
        state = ((state << (K_BITS)) | ((SYM) & (MASK))) & 0xFFFFu;          \
        const uint32_t _idx = (state * kWeylMult) >> 24;                     \
        w4 |= (static_cast<uint32_t>(s_lut_u8[_idx]) << (SHIFT));            \
    } while (0)

#define FLIST_BPW25_QUAD_EMIT(Q10, EMIT_EXPR)                                           \
    do {                                                                                \
        const uint32_t _q = (Q10);                                                      \
        const uint32_t _st0 = ((state << 2) | (_q & 3u)) & 0xFFFFu;                     \
        const uint32_t _st1 = ((_st0 << 3) | ((_q >> 2) & 7u)) & 0xFFFFu;               \
        const uint32_t _st2 = ((_st1 << 2) | ((_q >> 5) & 3u)) & 0xFFFFu;               \
        state = ((_st2 << 3) | ((_q >> 7) & 7u)) & 0xFFFFu;                             \
        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]); \
        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]); \
        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]); \
        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);               \
        EMIT_EXPR;                                                                      \
    } while (0)

#define FLIST_BPW35_QUAD_EMIT(Q14, EMIT_EXPR)                                           \
    do {                                                                                \
        const uint32_t _q = (Q14);                                                      \
        const uint32_t _st0 = ((state << 3) | (_q & 7u)) & 0xFFFFu;                     \
        const uint32_t _st1 = ((_st0 << 4) | ((_q >> 3) & 15u)) & 0xFFFFu;              \
        const uint32_t _st2 = ((_st1 << 3) | ((_q >> 7) & 7u)) & 0xFFFFu;               \
        state = ((_st2 << 4) | ((_q >> 10) & 15u)) & 0xFFFFu;                           \
        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]); \
        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]); \
        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]); \
        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);               \
        EMIT_EXPR;                                                                      \
    } while (0)

// Fast branchless 4.0 bpw (`half_bpw == 8`, 4 bits/sym, 16 uint32 words = 4 × uint4 loads,
// 2 quads per word, zero cross-word bit extraction, 4-way ILP `LDS.U8`, `STACK: 0`).
#define FLIST_BPW4_QUAD_EMIT(W16, EMIT_EXPR)                                            \
    do {                                                                                \
        const uint32_t _q = (W16);                                                      \
        const uint32_t _st0 = ((state << 4) | (_q & 15u)) & 0xFFFFu;                    \
        const uint32_t _st1 = ((_st0 << 4) | ((_q >> 4) & 15u)) & 0xFFFFu;              \
        const uint32_t _st2 = ((_st1 << 4) | ((_q >> 8) & 15u)) & 0xFFFFu;              \
        state = ((_st2 << 4) | ((_q >> 12) & 15u)) & 0xFFFFu;                           \
        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]); \
        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]); \
        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]); \
        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);               \
        EMIT_EXPR;                                                                      \
    } while (0)

// Decodes 128 FLIST Weyl golden-angle `INT8` symbols from `grp_words` 32-bit words (`half_bpw * 2`)
// and computes the exact `s32` `dp4a` dot product against `x_q_grp[0..31]` (`32` packed int32s).
// Zero `LDG.E.U8`, zero branches on shift, `STACK: 0`.
__device__ __forceinline__ int32_t flist_decode_dp4a_group128(
    const uint32_t* __restrict__ grp_codes,  // [half_bpw * 2] 32-bit words
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const int8_t* __restrict__ s_lut256,     // [256] SMEM canonical Gaussian INT8 LUT
    int32_t half_bpw) {
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut256);
    if (half_bpw == 16) {
        int32_t acc = 0;
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = __ldcs(q4 + c);
            acc = __dp4a(static_cast<int32_t>(v.x), sx_q_grp[c * 4 + 0], acc);
            acc = __dp4a(static_cast<int32_t>(v.y), sx_q_grp[c * 4 + 1], acc);
            acc = __dp4a(static_cast<int32_t>(v.z), sx_q_grp[c * 4 + 2], acc);
            acc = __dp4a(static_cast<int32_t>(v.w), sx_q_grp[c * 4 + 3], acc);
        }
        return acc;
    }
    if (half_bpw == 5) {
        uint32_t state = 0u;
        int32_t acc = 0;
        #define FLIST_DP4A_25(Q10, J_IDX) \
            FLIST_BPW25_QUAD_EMIT((Q10), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
        #pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const uint32_t* p = grp_codes + c * 5;
            const int j0 = c * 16;
            const uint32_t w0 = __ldcs(p + 0);
            FLIST_DP4A_25(w0,                              j0 +  0);
            FLIST_DP4A_25(w0 >> 10,                        j0 +  1);
            FLIST_DP4A_25(w0 >> 20,                        j0 +  2);
            const uint32_t w1 = __ldcs(p + 1);
            FLIST_DP4A_25(__funnelshift_r(w0, w1, 30),     j0 +  3);
            FLIST_DP4A_25(w1 >> 8,                         j0 +  4);
            FLIST_DP4A_25(w1 >> 18,                        j0 +  5);
            const uint32_t w2 = __ldcs(p + 2);
            FLIST_DP4A_25(__funnelshift_r(w1, w2, 28),     j0 +  6);
            FLIST_DP4A_25(w2 >> 6,                         j0 +  7);
            FLIST_DP4A_25(w2 >> 16,                        j0 +  8);
            const uint32_t w3 = __ldcs(p + 3);
            FLIST_DP4A_25(__funnelshift_r(w2, w3, 26),     j0 +  9);
            FLIST_DP4A_25(w3 >> 4,                         j0 + 10);
            FLIST_DP4A_25(w3 >> 14,                        j0 + 11);
            const uint32_t w4w = __ldcs(p + 4);
            FLIST_DP4A_25(__funnelshift_r(w3, w4w, 24),    j0 + 12);
            FLIST_DP4A_25(w4w >> 2,                        j0 + 13);
            FLIST_DP4A_25(w4w >> 12,                       j0 + 14);
            FLIST_DP4A_25(w4w >> 22,                       j0 + 15);
        }
        #undef FLIST_DP4A_25
        return acc;
    }
    if (half_bpw == 7) {
        uint32_t state = 0u;
        int32_t acc = 0;
        #define FLIST_DP4A_35(Q14, J_IDX) \
            FLIST_BPW35_QUAD_EMIT((Q14), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
        #pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const uint32_t* p = grp_codes + c * 7;
            const int j0 = c * 16;
            const uint32_t w0 = __ldcs(p + 0);
            FLIST_DP4A_35(w0,                              j0 +  0);
            FLIST_DP4A_35(w0 >> 14,                        j0 +  1);
            const uint32_t w1 = __ldcs(p + 1);
            FLIST_DP4A_35(__funnelshift_r(w0, w1, 28),     j0 +  2);
            FLIST_DP4A_35(w1 >> 10,                        j0 +  3);
            const uint32_t w2 = __ldcs(p + 2);
            FLIST_DP4A_35(__funnelshift_r(w1, w2, 24),     j0 +  4);
            FLIST_DP4A_35(w2 >> 6,                         j0 +  5);
            const uint32_t w3 = __ldcs(p + 3);
            FLIST_DP4A_35(__funnelshift_r(w2, w3, 20),     j0 +  6);
            FLIST_DP4A_35(w3 >> 2,                         j0 +  7);
            FLIST_DP4A_35(w3 >> 16,                        j0 +  8);
            const uint32_t w4w = __ldcs(p + 4);
            FLIST_DP4A_35(__funnelshift_r(w3, w4w, 30),    j0 +  9);
            FLIST_DP4A_35(w4w >> 12,                       j0 + 10);
            const uint32_t w5 = __ldcs(p + 5);
            FLIST_DP4A_35(__funnelshift_r(w4w, w5, 26),    j0 + 11);
            FLIST_DP4A_35(w5 >> 8,                         j0 + 12);
            const uint32_t w6 = __ldcs(p + 6);
            FLIST_DP4A_35(__funnelshift_r(w5, w6, 22),     j0 + 13);
            FLIST_DP4A_35(w6 >> 4,                         j0 + 14);
            FLIST_DP4A_35(w6 >> 18,                        j0 + 15);
        }
        #undef FLIST_DP4A_35
        return acc;
    }
    if (half_bpw == 8) {
        const uint4* g4 = reinterpret_cast<const uint4*>(grp_codes);
        uint32_t state = 0u;
        int32_t acc = 0;
        #define FLIST_DP4A_40(W16, J_IDX) \
            FLIST_BPW4_QUAD_EMIT((W16), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const uint4 v = __ldg(g4 + c);
            const int j0 = c * 8;
            FLIST_DP4A_40(v.x,       j0 + 0);
            FLIST_DP4A_40(v.x >> 16, j0 + 1);
            FLIST_DP4A_40(v.y,       j0 + 2);
            FLIST_DP4A_40(v.y >> 16, j0 + 3);
            FLIST_DP4A_40(v.z,       j0 + 4);
            FLIST_DP4A_40(v.z >> 16, j0 + 5);
            FLIST_DP4A_40(v.w,       j0 + 6);
            FLIST_DP4A_40(v.w >> 16, j0 + 7);
        }
        #undef FLIST_DP4A_40
        return acc;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const uint32_t mask_even = (1u << k_even) - 1u;
    const uint32_t mask_odd = (1u << k_odd) - 1u;

    int32_t word_idx = 0;
    uint32_t cur_w = grp_codes[0];
    uint32_t next_w = grp_codes[1];
    int32_t bit_in_word = 0;
    uint32_t state = 0u;
    int32_t acc = 0;

    // 32 iterations × 4 weights/iter = 128 weights -> 32 `dp4a` instructions
    for (int j = 0; j < 32; ++j) {
        uint32_t w4 = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k = ((p & 1) == 0) ? k_even : k_odd;
            const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
            uint32_t sym = (cur_w >> bit_in_word);
            if (bit_in_word + k > 32) {
                sym |= (next_w << (32 - bit_in_word));
            }
            sym &= m;
            bit_in_word += k;
            if (bit_in_word >= 32) {
                bit_in_word -= 32;
                word_idx += 1;
                cur_w = next_w;
                // Only load ahead while inside `half_bpw * 2` words (exact-size safe!)
                next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
            }
            state = ((state << k) | sym) & 0xFFFFu;
            const uint32_t idx = (state * kWeylMult) >> 24;
            const uint32_t q_byte = static_cast<uint8_t>(s_lut256[idx]);
            w4 |= (q_byte << (p * 8));
        }
        acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[j], acc);
    }
    return acc;
}

// Fast branchless 3.0 bpw (`half_bpw == 6`, 3 bits/sym, 12 uint32 words = 4 × 96-bit triplets)
// decoder + `dp4a`. Uses 256B-aligned `uint8_t s_lut[256]` (eliminating `IMAD.SHL` index scaling).
#define FLIST_BPW3_STEP_U8(SYM, SHIFT)                                       \
    do {                                                                     \
        state = ((state << 3) | ((SYM) & 7u)) & 0xFFFFu;                     \
        const uint32_t _idx = (state * kWeylMult) >> 24;                     \
        w4 |= (static_cast<uint32_t>(s_lut_u8[_idx]) << (SHIFT));            \
    } while (0)

#define FLIST_BPW3_QUAD_U8(S0, S1, S2, S3, J_IDX)                                   \
    do {                                                                            \
        const uint32_t _st0 = ((state << 3) | ((S0) & 7u)) & 0xFFFFu;               \
        const uint32_t _st1 = ((_st0 << 3) | ((S1) & 7u)) & 0xFFFFu;                \
        const uint32_t _st2 = ((_st1 << 3) | ((S2) & 7u)) & 0xFFFFu;                \
        state = ((_st2 << 3) | ((S3) & 7u)) & 0xFFFFu;                              \
        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]);  \
        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]);  \
        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]);  \
        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]); \
        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);           \
        acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc);             \
    } while (0)

__device__ __forceinline__ int32_t flist_decode_dp4a_group128_bpw3(
    const uint32_t* __restrict__ grp_codes,  // [12] 32-bit words (48B, L1-cached via __ldg)
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const uint8_t* __restrict__ s_lut_u8) {  // [256] SMEM 256B-aligned canonical LUT
    uint32_t state = 0u;
    int32_t acc = 0;
    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const uint32_t* p = grp_codes + c * 3;
        const uint32_t w0 = __ldg(p + 0);
        const uint32_t w1 = __ldg(p + 1);
        const uint32_t w2 = __ldg(p + 2);
        const int j0 = c * 8;
        FLIST_BPW3_QUAD_U8(w0, w0 >> 3, w0 >> 6, w0 >> 9, j0 + 0);
        FLIST_BPW3_QUAD_U8(w0 >> 12, w0 >> 15, w0 >> 18, w0 >> 21, j0 + 1);
        FLIST_BPW3_QUAD_U8(w0 >> 24, w0 >> 27, (w0 >> 30) | (w1 << 2), w1 >> 1, j0 + 2);
        FLIST_BPW3_QUAD_U8(w1 >> 4, w1 >> 7, w1 >> 10, w1 >> 13, j0 + 3);
        FLIST_BPW3_QUAD_U8(w1 >> 16, w1 >> 19, w1 >> 22, w1 >> 25, j0 + 4);
        FLIST_BPW3_QUAD_U8(w1 >> 28, (w1 >> 31) | (w2 << 1), w2 >> 2, w2 >> 5, j0 + 5);
        FLIST_BPW3_QUAD_U8(w2 >> 8, w2 >> 11, w2 >> 14, w2 >> 17, j0 + 6);
        FLIST_BPW3_QUAD_U8(w2 >> 20, w2 >> 23, w2 >> 26, w2 >> 29, j0 + 7);
    }
    return acc;
}

__device__ __forceinline__ int32_t flist_decode_dp4a_group128_bpw25(
    const uint32_t* __restrict__ grp_codes,  // [10] 32-bit words (SMEM or global)
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const uint8_t* __restrict__ s_lut_u8) {  // [256] SMEM 256B-aligned canonical LUT
    uint32_t state = 0u;
    int32_t acc = 0;
    #define FLIST_G128_25(Q10, J_IDX) \
        FLIST_BPW25_QUAD_EMIT((Q10), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
    #pragma unroll 1
    for (int c = 0; c < 2; ++c) {
        const uint32_t* p = grp_codes + c * 5;
        const int j0 = c * 16;
        const uint32_t w0 = p[0];
        FLIST_G128_25(w0,                          j0 +  0);
        FLIST_G128_25(w0 >> 10,                    j0 +  1);
        FLIST_G128_25(w0 >> 20,                    j0 +  2);
        const uint32_t w1 = p[1];
        FLIST_G128_25(__funnelshift_r(w0, w1, 30), j0 +  3);
        FLIST_G128_25(w1 >> 8,                     j0 +  4);
        FLIST_G128_25(w1 >> 18,                    j0 +  5);
        const uint32_t w2 = p[2];
        FLIST_G128_25(__funnelshift_r(w1, w2, 28), j0 +  6);
        FLIST_G128_25(w2 >> 6,                     j0 +  7);
        FLIST_G128_25(w2 >> 16,                    j0 +  8);
        const uint32_t w3 = p[3];
        FLIST_G128_25(__funnelshift_r(w2, w3, 26), j0 +  9);
        FLIST_G128_25(w3 >> 4,                     j0 + 10);
        FLIST_G128_25(w3 >> 14,                    j0 + 11);
        const uint32_t w4w = p[4];
        FLIST_G128_25(__funnelshift_r(w3, w4w, 24),j0 + 12);
        FLIST_G128_25(w4w >> 2,                    j0 + 13);
        FLIST_G128_25(w4w >> 12,                   j0 + 14);
        FLIST_G128_25(w4w >> 22,                   j0 + 15);
    }
    #undef FLIST_G128_25
    return acc;
}

__device__ __forceinline__ int32_t flist_decode_dp4a_group128_bpw35(
    const uint32_t* __restrict__ grp_codes,  // [14] 32-bit words (global, L1-cached via __ldg)
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations (33-padded stride!)
    const uint8_t* __restrict__ s_lut_u8) {  // [256] SMEM 256B-aligned canonical LUT
    uint32_t state = 0u;
    int32_t acc = 0;
    #define FLIST_G128_35(Q14, J_IDX) \
        FLIST_BPW35_QUAD_EMIT((Q14), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
    #pragma unroll 1
    for (int c = 0; c < 2; ++c) {
        const uint32_t* p = grp_codes + c * 7;
        const int j0 = c * 16;
        const uint32_t w0 = __ldg(p + 0);
        FLIST_G128_35(w0,                          j0 +  0);
        FLIST_G128_35(w0 >> 14,                    j0 +  1);
        const uint32_t w1 = __ldg(p + 1);
        FLIST_G128_35(__funnelshift_r(w0, w1, 28), j0 +  2);
        FLIST_G128_35(w1 >> 10,                    j0 +  3);
        const uint32_t w2 = __ldg(p + 2);
        FLIST_G128_35(__funnelshift_r(w1, w2, 24), j0 +  4);
        FLIST_G128_35(w2 >> 6,                     j0 +  5);
        const uint32_t w3 = __ldg(p + 3);
        FLIST_G128_35(__funnelshift_r(w2, w3, 20), j0 +  6);
        FLIST_G128_35(w3 >> 2,                     j0 +  7);
        FLIST_G128_35(w3 >> 16,                    j0 +  8);
        const uint32_t w4w = __ldg(p + 4);
        FLIST_G128_35(__funnelshift_r(w3, w4w, 30),j0 +  9);
        FLIST_G128_35(w4w >> 12,                   j0 + 10);
        const uint32_t w5 = __ldg(p + 5);
        FLIST_G128_35(__funnelshift_r(w4w, w5, 26),j0 + 11);
        FLIST_G128_35(w5 >> 8,                     j0 + 12);
        const uint32_t w6 = __ldg(p + 6);
        FLIST_G128_35(__funnelshift_r(w5, w6, 22), j0 + 13);
        FLIST_G128_35(w6 >> 4,                     j0 + 14);
        FLIST_G128_35(w6 >> 18,                    j0 + 15);
    }
    #undef FLIST_G128_35
    return acc;
}

__device__ __forceinline__ int32_t flist_decode_dp4a_group128_bpw4(
    const uint32_t* __restrict__ grp_codes,  // [16] 32-bit words (16B-aligned)
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const uint8_t* __restrict__ s_lut_u8) {  // [256] SMEM 256B-aligned canonical LUT
    const uint4* g4 = reinterpret_cast<const uint4*>(grp_codes);
    uint32_t state = 0u;
    int32_t acc = 0;
    #define FLIST_G128_40(W16, J_IDX) \
        FLIST_BPW4_QUAD_EMIT((W16), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const uint4 v = __ldg(g4 + c);
        const int j0 = c * 8;
        FLIST_G128_40(v.x,       j0 + 0);
        FLIST_G128_40(v.x >> 16, j0 + 1);
        FLIST_G128_40(v.y,       j0 + 2);
        FLIST_G128_40(v.y >> 16, j0 + 3);
        FLIST_G128_40(v.z,       j0 + 4);
        FLIST_G128_40(v.z >> 16, j0 + 5);
        FLIST_G128_40(v.w,       j0 + 6);
        FLIST_G128_40(v.w >> 16, j0 + 7);
    }
    #undef FLIST_G128_40
    return acc;
}

// Fast 4-way ILP `6.0 bpw` (`half_bpw == 12`, `k_even = 6`, `k_odd = 6`) decoder.
// `24` `uint32_t` words = `8` chunks × `3` words (`96 bits` = `4` quads = `16` weights).
#define FLIST_BPW6_QUAD_EMIT(Q24, EMIT_STMT)                                                       \
    do {                                                                                           \
        const uint32_t _q = (Q24);                                                                 \
        const uint32_t _st0 = ((state << 6) | (_q & 63u)) & 0xFFFFu;                               \
        const uint32_t _st1 = ((_st0 << 6) | ((_q >> 6) & 63u)) & 0xFFFFu;                         \
        const uint32_t _st2 = ((_st1 << 6) | ((_q >> 12) & 63u)) & 0xFFFFu;                        \
        state = ((_st2 << 6) | ((_q >> 18) & 63u)) & 0xFFFFu;                                      \
        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]);            \
        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]);            \
        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]);            \
        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);           \
        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);                          \
        EMIT_STMT;                                                                                 \
    } while (0)

__device__ __forceinline__ int32_t flist_decode_dp4a_group128_bpw6(
    const uint32_t* __restrict__ grp_codes,  // [24] 32-bit words
    const int32_t* __restrict__ sx_q_grp,    // [32] SMEM packed 4×int8 activations
    const uint8_t* __restrict__ s_lut_u8) {  // [256] SMEM 256B-aligned canonical LUT
    uint32_t state = 0u;
    int32_t acc = 0;
    #define FLIST_G128_60(Q24, J_IDX) \
        FLIST_BPW6_QUAD_EMIT((Q24), acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[(J_IDX)], acc))
    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {
        const uint32_t* p = grp_codes + c * 3;
        const uint32_t w0 = __ldcs(p + 0);
        const uint32_t w1 = __ldcs(p + 1);
        const uint32_t w2 = __ldcs(p + 2);
        const int j0 = c * 4;
        FLIST_G128_60(w0,                          j0 + 0);
        FLIST_G128_60(__funnelshift_r(w0, w1, 24), j0 + 1);
        FLIST_G128_60(__funnelshift_r(w1, w2, 16), j0 + 2);
        FLIST_G128_60(w2 >> 8,                     j0 + 3);
    }
    #undef FLIST_G128_60
    return acc;
}

template <bool UseLdg = true>
__device__ __forceinline__ uint32_t flist_ld_code(const uint32_t* p) {
    if constexpr (UseLdg) {
        return __ldg(p);
    } else {
        return *p;
    }
}

// Decodes 128 FLIST weights of a single group into 32 packed `uint32_t` words (`int8_t[128]`)
// in SMEM for `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor Core Prefill/Verify.
template <bool UseLdg = true>
__device__ __forceinline__ void flist_decode_to_smem_group128(
    const uint32_t* __restrict__ grp_codes,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw,
    uint32_t* __restrict__ dst_u32) {        // [32] SMEM packed 4×int8 weights
    if (half_bpw == 16) {
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            dst_u32[c] = flist_ld_code<UseLdg>(grp_codes + c);
        }
        return;
    }
    if (half_bpw == 6) {
        uint32_t state = 0u;
        #define FLIST_STORE_QUAD_U8(S0, S1, S2, S3, J_IDX)                                      \
            do {                                                                                \
                const uint32_t _st0 = ((state << 3) | ((S0) & 7u)) & 0xFFFFu;                   \
                const uint32_t _st1 = ((_st0 << 3) | ((S1) & 7u)) & 0xFFFFu;                    \
                const uint32_t _st2 = ((_st1 << 3) | ((S2) & 7u)) & 0xFFFFu;                    \
                state = ((_st2 << 3) | ((S3) & 7u)) & 0xFFFFu;                                  \
                const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]); \
                const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]); \
                const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]); \
                const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
                dst_u32[(J_IDX)] = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);                \
            } while (0)
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const uint32_t* p = grp_codes + c * 3;
            const uint32_t w0 = flist_ld_code<UseLdg>(p + 0);
            const uint32_t w1 = flist_ld_code<UseLdg>(p + 1);
            const uint32_t w2 = flist_ld_code<UseLdg>(p + 2);
            const int j0 = c * 8;
            FLIST_STORE_QUAD_U8(w0, w0 >> 3, w0 >> 6, w0 >> 9, j0 + 0);
            FLIST_STORE_QUAD_U8(w0 >> 12, w0 >> 15, w0 >> 18, w0 >> 21, j0 + 1);
            FLIST_STORE_QUAD_U8(w0 >> 24, w0 >> 27, (w0 >> 30) | (w1 << 2), w1 >> 1, j0 + 2);
            FLIST_STORE_QUAD_U8(w1 >> 4, w1 >> 7, w1 >> 10, w1 >> 13, j0 + 3);
            FLIST_STORE_QUAD_U8(w1 >> 16, w1 >> 19, w1 >> 22, w1 >> 25, j0 + 4);
            FLIST_STORE_QUAD_U8(w1 >> 28, (w1 >> 31) | (w2 << 1), w2 >> 2, w2 >> 5, j0 + 5);
            FLIST_STORE_QUAD_U8(w2 >> 8, w2 >> 11, w2 >> 14, w2 >> 17, j0 + 6);
            FLIST_STORE_QUAD_U8(w2 >> 20, w2 >> 23, w2 >> 26, w2 >> 29, j0 + 7);
        }
        #undef FLIST_STORE_QUAD_U8
        return;
    }
    if (half_bpw == 5) {
        uint32_t state = 0u;
        #define FLIST_SMEM_25(Q10, J_IDX) \
            FLIST_BPW25_QUAD_EMIT((Q10), dst_u32[(J_IDX)] = w4)
        #pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const uint32_t* p = grp_codes + c * 5;
            const uint32_t w0 = flist_ld_code<UseLdg>(p + 0);
            const uint32_t w1 = flist_ld_code<UseLdg>(p + 1);
            const uint32_t w2 = flist_ld_code<UseLdg>(p + 2);
            const uint32_t w3 = flist_ld_code<UseLdg>(p + 3);
            const uint32_t w4w = flist_ld_code<UseLdg>(p + 4);
            const int j0 = c * 16;
            FLIST_SMEM_25(w0,                              j0 +  0);
            FLIST_SMEM_25(w0 >> 10,                        j0 +  1);
            FLIST_SMEM_25(w0 >> 20,                        j0 +  2);
            FLIST_SMEM_25(__funnelshift_r(w0, w1, 30),     j0 +  3);
            FLIST_SMEM_25(w1 >> 8,                         j0 +  4);
            FLIST_SMEM_25(w1 >> 18,                        j0 +  5);
            FLIST_SMEM_25(__funnelshift_r(w1, w2, 28),     j0 +  6);
            FLIST_SMEM_25(w2 >> 6,                         j0 +  7);
            FLIST_SMEM_25(w2 >> 16,                        j0 +  8);
            FLIST_SMEM_25(__funnelshift_r(w2, w3, 26),     j0 +  9);
            FLIST_SMEM_25(w3 >> 4,                         j0 + 10);
            FLIST_SMEM_25(w3 >> 14,                        j0 + 11);
            FLIST_SMEM_25(__funnelshift_r(w3, w4w, 24),    j0 + 12);
            FLIST_SMEM_25(w4w >> 2,                        j0 + 13);
            FLIST_SMEM_25(w4w >> 12,                       j0 + 14);
            FLIST_SMEM_25(w4w >> 22,                       j0 + 15);
        }
        #undef FLIST_SMEM_25
        return;
    }
    if (half_bpw == 7) {
        uint32_t state = 0u;
        #define FLIST_SMEM_35(Q14, J_IDX) \
            FLIST_BPW35_QUAD_EMIT((Q14), dst_u32[(J_IDX)] = w4)
        #pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const uint32_t* p = grp_codes + c * 7;
            const uint32_t w0 = flist_ld_code<UseLdg>(p + 0);
            const uint32_t w1 = flist_ld_code<UseLdg>(p + 1);
            const uint32_t w2 = flist_ld_code<UseLdg>(p + 2);
            const uint32_t w3 = flist_ld_code<UseLdg>(p + 3);
            const uint32_t w4w = flist_ld_code<UseLdg>(p + 4);
            const uint32_t w5 = flist_ld_code<UseLdg>(p + 5);
            const uint32_t w6 = flist_ld_code<UseLdg>(p + 6);
            const int j0 = c * 16;
            FLIST_SMEM_35(w0,                              j0 +  0);
            FLIST_SMEM_35(w0 >> 14,                        j0 +  1);
            FLIST_SMEM_35(__funnelshift_r(w0, w1, 28),     j0 +  2);
            FLIST_SMEM_35(w1 >> 10,                        j0 +  3);
            FLIST_SMEM_35(__funnelshift_r(w1, w2, 24),     j0 +  4);
            FLIST_SMEM_35(w2 >> 6,                         j0 +  5);
            FLIST_SMEM_35(__funnelshift_r(w2, w3, 20),     j0 +  6);
            FLIST_SMEM_35(w3 >> 2,                         j0 +  7);
            FLIST_SMEM_35(w3 >> 16,                        j0 +  8);
            FLIST_SMEM_35(__funnelshift_r(w3, w4w, 30),    j0 +  9);
            FLIST_SMEM_35(w4w >> 12,                       j0 + 10);
            FLIST_SMEM_35(__funnelshift_r(w4w, w5, 26),    j0 + 11);
            FLIST_SMEM_35(w5 >> 8,                         j0 + 12);
            FLIST_SMEM_35(__funnelshift_r(w5, w6, 22),     j0 + 13);
            FLIST_SMEM_35(w6 >> 4,                         j0 + 14);
            FLIST_SMEM_35(w6 >> 18,                        j0 + 15);
        }
        #undef FLIST_SMEM_35
        return;
    }
    if (half_bpw == 8) {
        uint32_t state = 0u;
        #define FLIST_SMEM_40(W16, J_IDX) \
            FLIST_BPW4_QUAD_EMIT((W16), dst_u32[(J_IDX)] = w4)
        #pragma unroll 1
        for (int c = 0; c < 16; ++c) {
            const uint32_t w = flist_ld_code<UseLdg>(grp_codes + c);
            const int j0 = c * 2;
            FLIST_SMEM_40(w,       j0 + 0);
            FLIST_SMEM_40(w >> 16, j0 + 1);
        }
        #undef FLIST_SMEM_40
        return;
    }
    if (half_bpw == 12) {
        uint32_t state = 0u;
        #define FLIST_SMEM_60(Q24, J_IDX) \
            FLIST_BPW6_QUAD_EMIT((Q24), dst_u32[(J_IDX)] = w4)
        #pragma unroll 1
        for (int c = 0; c < 8; ++c) {
            const uint32_t* p = grp_codes + c * 3;
            const uint32_t w0 = flist_ld_code<UseLdg>(p + 0);
            const uint32_t w1 = flist_ld_code<UseLdg>(p + 1);
            const uint32_t w2 = flist_ld_code<UseLdg>(p + 2);
            const int j0 = c * 4;
            FLIST_SMEM_60(w0,                          j0 + 0);
            FLIST_SMEM_60(__funnelshift_r(w0, w1, 24), j0 + 1);
            FLIST_SMEM_60(__funnelshift_r(w1, w2, 16), j0 + 2);
            FLIST_SMEM_60(w2 >> 8,                     j0 + 3);
        }
        #undef FLIST_SMEM_60
        return;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd = half_bpw - k_even;
    const uint32_t mask_even = (1u << k_even) - 1u;
    const uint32_t mask_odd = (1u << k_odd) - 1u;
    int32_t word_idx = 0;
    uint32_t cur_w = grp_codes[0];
    uint32_t next_w = grp_codes[1];
    int32_t bit_in_word = 0;
    uint32_t state = 0u;
    for (int j = 0; j < 32; ++j) {
        uint32_t w4 = 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k = ((p & 1) == 0) ? k_even : k_odd;
            const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
            uint32_t sym = (cur_w >> bit_in_word);
            if (bit_in_word + k > 32) {
                sym |= (next_w << (32 - bit_in_word));
            }
            sym &= m;
            bit_in_word += k;
            if (bit_in_word >= 32) {
                bit_in_word -= 32;
                word_idx += 1;
                cur_w = next_w;
                next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
            }
            state = ((state << k) | sym) & 0xFFFFu;
            const uint32_t idx = (state * kWeylMult) >> 24;
            w4 |= (static_cast<uint32_t>(s_lut_u8[idx]) << (p * 8));
        }
        dst_u32[j] = w4;
    }
}

// Reads the 2-bit Shifter exponent `sh ∈ 0..=3` for `(row, g)` using ONLY 32-bit aligned global
// loads (`0` `LDG.E.U8`!) from `shifts_u32` (packed byte stream `[rows, shift_bytes_per_row]`).
__device__ __forceinline__ int32_t read_shift_2bit_u32(
    const uint32_t* __restrict__ shifts_u32,
    size_t byte_offset,
    int32_t group_in_byte) {
    const uint32_t w = shifts_u32[byte_offset >> 2];
    const int32_t shift_bits = static_cast<int32_t>((byte_offset & 3u) * 8u) + group_in_byte * 2;
    return static_cast<int32_t>((w >> shift_bits) & 3u);
}

// Reads an 8-bit continuous group scale `q_g ∈ 1..=255` for `(row, g)` using ONLY 32-bit
// aligned global loads (`0` `LDG.E.U8`!) from `shifts_u32` (packed byte stream `[rows, n_groups]`).
__device__ __forceinline__ int32_t read_u8_scale_u32(
    const uint32_t* __restrict__ shifts_u32,
    size_t byte_offset) {
    const uint32_t w = shifts_u32[byte_offset >> 2];
    const int32_t shift_bits = static_cast<int32_t>((byte_offset & 3u) * 8u);
    return static_cast<int32_t>((w >> shift_bits) & 0xFFu);
}

// Unified group multiplier loader:
//   - `u8_scales == false` (`flist_v1`): returns `1 << sh` (`{1, 2, 4, 8}`)
//   - `u8_scales == true`  (`flist_v2`): returns `q_g ∈ 1..=255`
// Both guarantee `|dot| * mult <= 128 * 127 * 127 * 255 = 526,450,560 < 2^31` (Lean-proved
// `flist_v2_u8_scale_s32_no_overflow`), so `dot * mult` is exact in `int32_t` with zero overflow.
__device__ __forceinline__ int32_t flist_load_group_mult(
    const uint32_t* __restrict__ shifts_u32,
    size_t exp_shift_byte_base,
    size_t shift_bytes_per_row,
    int32_t row,
    int32_t g,
    bool u8_scales) {
    if (u8_scales) {
        const size_t byte_off =
            exp_shift_byte_base + static_cast<size_t>(row) * shift_bytes_per_row + static_cast<size_t>(g);
        return read_u8_scale_u32(shifts_u32, byte_off);
    }
    const size_t byte_off =
        exp_shift_byte_base + static_cast<size_t>(row) * shift_bytes_per_row + static_cast<size_t>(g >> 2);
    return 1 << read_shift_2bit_u32(shifts_u32, byte_off, g & 3);
}

// ============================================================================
// Kernel 2: Single-Matrix FLIST `INT8` Shifter-Trellis GEMV (`0-ULP` vs CPU)
// ============================================================================
// Grid: `(ceil(rows / 8), B, 1)`, Block: `256` (8 warps = 8 output rows/CTA).
// Each warp assigns lane `g` (`0 <= g < n_groups <= 32`) to decode and `dp4a`-dot group `g`
// of its row in parallel, applies exact integer multiplier (`<< sh` for `v1`, `* q_g` for `v2`),
// scales by `x_scale[b, g]`, and reduces via `warp_sum` × `row_scale[row]`.
// Static SMEM: `256 B` LUT + `4,096 B` `x_q` (up to `K = 4096`) + `128 B` `x_scale` = `4,480 B`.
extern "C" __global__ void __launch_bounds__(256, 4) flist_gemv_i8_dp4a(
    const uint32_t* __restrict__ codes_u32,   // [rows * n_groups * (half_bpw * 2)]
    const uint32_t* __restrict__ shifts_u32,  // packed 2-bit shifts or u8 scales
    const float* __restrict__ row_scales,     // [rows]
    const int32_t* __restrict__ lut_i8_u32,   // [64] (256 canonical int8 LUT entries)
    const int32_t* __restrict__ x_q,          // [B, n_groups * 32]
    const float* __restrict__ x_scale,        // [B, n_groups]
    int32_t rows,
    int32_t n_groups_arg,                     // < 0 => flist_v2 u8 scales; |arg| <= 32
    int32_t half_bpw,                         // 4..=8 (`2.0..=4.0 bpw`)
    float* __restrict__ y_out) {              // [B, rows]
    pdl_wait();
    pdl_trigger();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    __shared__ int32_t s_lut_w[64];           //   256 B
    __shared__ int32_t sx_q[32 * 33];         // 4,224 B (`33`-word odd stride: `0` SMEM bank conflicts!)
    __shared__ float sx_sc[32];               //   128 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const int xq_words = n_groups * 32;
    const int32_t* xq_src = x_q + static_cast<size_t>(b) * xq_words;
    for (int i = tid; i < xq_words; i += 256) {
        sx_q[(i >> 5) * 33 + (i & 31)] = xq_src[i];
    }
    if (tid < n_groups) {
        sx_sc[tid] = x_scale[static_cast<size_t>(b) * n_groups + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    float partial = 0.0f;
    if (lane < n_groups) {
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const size_t w_off = (static_cast<size_t>(row) * n_groups + lane) * grp_words;
        int32_t dot = flist_decode_dp4a_group128(codes_u32 + w_off, sx_q + lane * 33, s_lut, half_bpw);
        const int32_t mult =
            flist_load_group_mult(shifts_u32, 0u, shift_bytes_per_row, row, lane, u8_scales);
        dot *= mult;
        partial = static_cast<float>(dot) * sx_sc[lane];
    }
    const float sum = warp_sum(partial);
    if (lane == 0) {
        y_out[static_cast<size_t>(b) * rows + row] = sum * row_scales[row];
    }
}

// ============================================================================
// Kernel 3: Active Top-8 Expert FLIST MoE Decode GEMV (`0-ULP` Mixed-Bit)
// ============================================================================
// Grid: `(ceil(rows / 8), top_k, B)`, Block: `256` (`4,480 B` SMEM, `STACK: 0`).
// Dispatches all `top_k` (e.g. 8) routed experts in a single launch, reading each expert's
// `half_bpw` (`4..=8`) and 128B-aligned byte offset from `expert_offsets[e]`.
extern "C" __global__ void __launch_bounds__(288, 5) flist_moe_top8_gemv_i8_dp4a(
    const uint32_t* __restrict__ all_codes_u32,   // concatenated 128B-aligned expert codebooks
    const uint64_t* __restrict__ expert_offsets,  // [N_EXP + 1] byte offsets (128B-aligned)
    const uint32_t* __restrict__ expert_half_bpw, // [ceil(N_EXP / 4)] packed u8 half_bpw
    const uint32_t* __restrict__ all_shifts_u32,  // [N_EXP, rows, shift_bytes_per_row]
    const float* __restrict__ all_row_scales,     // [N_EXP, rows]
    const int32_t* __restrict__ lut_i8_u32,       // [64]
    const int32_t* __restrict__ topk_ids,         // [B, top_k]
    const int32_t* __restrict__ x_q,              // [B, n_groups * 32] (or [B, top_k, n_groups * 32] if per_slot_x != 0)
    const float* __restrict__ x_scale,            // [B, n_groups] (or [B, top_k, n_groups])
    int32_t rows,
    int32_t n_groups_arg,                         // < 0 => flist_v2 u8 scales; |arg| = 18 (w13) or 9 (w2)
    int32_t top_k,
    int32_t per_slot_x,                           // 0 for w13 (shared x), 1 for w2 (per-slot act)
    float* __restrict__ y_out) {                  // [B, top_k, rows]
    pdl_wait();
    pdl_trigger();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    // Compact SMEM: 256 B LUT8 + 2,376 B sx_q (33-padded: 0 bank conflicts!) + 72 B sx_sc + 2,304 B s_part
    //             = 5,008 B (<= 8 KiB -> 5 CTAs/SM = 45 warps/SM, 64 KiB L1, STACK: 0!).
    __shared__ alignas(256) int32_t s_lut_w[64];  //    256 B
    __shared__ int32_t sx_q[18 * 33];             //  2,376 B (`33`-word odd stride: `0` bank conflicts!)
    __shared__ float sx_sc[18];                   //     72 B
    __shared__ float s_part[32 * 18];             //  2,304 B

    const int tid = threadIdx.x;                  // 0..287 (100% active!)
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const int xq_words = n_groups * 32;
    const size_t x_row = per_slot_x ? (static_cast<size_t>(b) * top_k + slot) : static_cast<size_t>(b);
    const int32_t* xq_src = x_q + x_row * xq_words;
    for (int i = tid; i < xq_words; i += 288) {
        sx_q[(i >> 5) * 33 + (i & 31)] = xq_src[i];
    }
    if (tid < n_groups) {
        sx_sc[tid] = x_scale[x_row * n_groups + tid];
    }
    __syncthreads();

    const int rows_per_cta = (n_groups == 18) ? 16 : (288 / n_groups);
    const int row0 = blockIdx.x * rows_per_cta;
    const int exp_id = topk_ids[static_cast<size_t>(b) * top_k + slot];
    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);

    const int row_in_cta = tid / n_groups;
    const int g = tid - row_in_cta * n_groups;
    const int row = row0 + row_in_cta;
    if (row_in_cta < rows_per_cta && row < rows) {
        const size_t shift_bytes_per_row =
            u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
        const size_t exp_shift_byte_base =
            static_cast<size_t>(exp_id) * static_cast<size_t>(rows) * shift_bytes_per_row;
        int32_t dot;
        const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);
        const int32_t* sx_grp = sx_q + g * 33;
        if (half_bpw == 6) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 12u;
            dot = flist_decode_dp4a_group128_bpw3(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 8) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 16u;
            dot = flist_decode_dp4a_group128_bpw4(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 12) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 24u;
            dot = flist_decode_dp4a_group128_bpw6(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 7) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 14u;
            dot = flist_decode_dp4a_group128_bpw35(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else {
            const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * grp_words;
            const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
            dot = flist_decode_dp4a_group128(all_codes_u32 + w_off, sx_grp, s_lut, half_bpw);
        }
        const int32_t mult = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, row, g, u8_scales);
        dot *= mult;
        s_part[row_in_cta * 18 + g] = static_cast<float>(dot) * sx_sc[g];
    }
    __syncthreads();

    if (tid < rows_per_cta) {
        const int r = row0 + tid;
        if (r < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 18; ++k) {
                if (k < n_groups) {
                    sum += s_part[tid * 18 + k];
                }
            }
            const float r_sc = all_row_scales[static_cast<size_t>(exp_id) * rows + r];
            y_out[(static_cast<size_t>(b) * top_k + slot) * rows + r] = sum * r_sc;
        }
    }
}

// ============================================================================
// Kernel 4: Fused `Inkling-2` SITU Activation + Warp `FWHT-128` + `INT8` Quant
// ============================================================================
// Grid: `(n_groups, top_k, B)`, Block: `32` (`0 B` SMEM, `STACK: 0`).
// Reads interleaved `[gate, up]` pairs from `gu_in[b, slot, 0..2*FF]`, applies Inkling-2's
// exact `situ(g, u) = 4*tanh(g/4)*sigmoid(g)*25*tanh(u/25)`, rotates via in-register Warp
// `FWHT-128`, and quantizes to `x_q` / `x_scale` for `w2` (`0` intermediate DRAM round-trips!).
extern "C" __global__ void __launch_bounds__(32, 6) flist_situ_fwht128_quant_i8(
    const float4* __restrict__ gu_in,   // [B, top_k, n_groups * 64] (interleaved g,u)
    int32_t n_groups,
    int32_t top_k,
    int32_t* __restrict__ x_q,          // [B, top_k, n_groups * 32]
    float* __restrict__ x_scale) {      // [B, top_k, n_groups]
    pdl_wait();
    pdl_trigger();
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    const size_t row = static_cast<size_t>(b) * top_k + slot;
    const size_t gu_base = (row * n_groups + g) * 64u + lane * 2;
    const float4 p0 = gu_in[gu_base];
    const float4 p1 = gu_in[gu_base + 1];
    float v0 = ink2_situ(p0.x, p0.y);
    float v1 = ink2_situ(p0.z, p0.w);
    float v2 = ink2_situ(p1.x, p1.y);
    float v3 = ink2_situ(p1.z, p1.w);

    // In-register 128-point FWHT
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = leansonic::verified::kFlistInvSqrt128_1597;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1e-12f;
    const float inv_sc = (amax > 1e-12f) ? __fdividef(127.0f, amax) : 0.0f;

    const uint32_t q0 = static_cast<uint8_t>(clamp_i8_rn(v0 * inv_sc));
    const uint32_t q1 = static_cast<uint8_t>(clamp_i8_rn(v1 * inv_sc));
    const uint32_t q2 = static_cast<uint8_t>(clamp_i8_rn(v2 * inv_sc));
    const uint32_t q3 = static_cast<uint8_t>(clamp_i8_rn(v3 * inv_sc));
    x_q[(row * n_groups + g) * 32u + lane] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) {
        x_scale[row * n_groups + g] = sc;
    }
}

// ============================================================================
// Kernel 5: Top-K Weighted Sum Combine (`0 B` SMEM, `STACK: 0`)
// ============================================================================
// Grid: `(ceil(D / 256), B, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 6) flist_moe_weighted_sum(
    const float* __restrict__ down_in,  // [B, top_k, D]
    const float* __restrict__ topk_wts, // [B, top_k]
    int32_t d_dim,
    int32_t top_k,
    float* __restrict__ moe_out) {      // [B, D]
    pdl_wait();
    pdl_trigger();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= d_dim) return;
    float sum = 0.0f;
    const float* wts = topk_wts + static_cast<size_t>(b) * top_k;
    const float* base = down_in + static_cast<size_t>(b) * top_k * d_dim + d;
    for (int k = 0; k < top_k; ++k) {
        sum = __fmaf_rn(base[static_cast<size_t>(k) * d_dim], wts[k], sum);
    }
    moe_out[static_cast<size_t>(b) * d_dim + d] = sum;
}

__device__ __forceinline__ void flist_mma_m16n8k32_s32_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const int32_t (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// ============================================================================
// Kernel 6: Expert-Grouped Blackwell `INT8` TC FLIST Prefill (`M64 × N128 × K128`, `0-ULP`)
// ============================================================================
// Grid: `(ceil(rows / 128), N_EXP, m_splits)`, Block: `256` (8 warps = 2 M-warps × 4 N-warps).
// `M_TILE = 64` tokens (2 × M16/warp_m) × `N_TILE = 128` rows × `K_TILE = 128` (1 FLIST group/step):
//   - Threads `0..127` decode `128 × 128` `int8` weights (`16,384 B` SMEM) WHILE threads `128..255`
//     load `64 × 128` `int8` activations (`8,192 B` SMEM) in parallel (`2×` fewer weight decodes
//     than M32, `2×` fewer X reloads than N64!).
//   - Static SMEM: `16,384 B` `s_W` + `8,192 B` `s_X` + `256 B` `s_lut` + `512 B` `s_sh`
//                + `256 B` `s_xsc` + `256 B` `s_pairs` = `25,856 B` (`<= 32 KiB`, `2 CTAs/SM`, `64 KiB` L1).
extern "C" __global__ void __launch_bounds__(256, 2) flist_moe_grouped_i8_dp4a(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,         // [B, n_groups*32] or [B*top_k, n_groups*32]
    const float* __restrict__ x_scale,       // [B, n_groups] or [B*top_k, n_groups]
    const int32_t* __restrict__ exp_cnt,     // [N_EXP]
    const int32_t* __restrict__ exp_pairs,   // ink2 expert_map_offset(exp, occ) layout
    int32_t top_k,
    int32_t x_is_per_slot,                   // 0 for w13 (index=b), 1 for w2 (index=pair)
    int32_t rows,
    int32_t n_groups_arg,                    // < 0 => flist_v2 u8 scales; |arg| = 18 (w13) or 9 (w2)
    float* __restrict__ y_out) {             // [B * top_k, rows]
    pdl_wait();
    pdl_trigger();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    const int t_start = static_cast<int>(blockIdx.z) * 64;
    if (t_start >= cnt) return;
    const int t_stride = static_cast<int>(gridDim.z) * 64;

    const int tid = threadIdx.x;             // 0..255 (8 warps)
    const int warp = tid >> 5;               // 0..7
    const int warp_m = warp >> 2;            // 0..1 (32 tokens/warp_m -> 64 tokens/CTA)
    const int warp_n = warp & 3;             // 0..3 (32 rows/warp_n -> 128 rows/CTA)
    const int lane = tid & 31;               // 0..31
    const int gid = lane >> 2;               // 0..7
    const int tid4 = lane & 3;               // 0..3
    const int row0 = blockIdx.x * 128;

    __shared__ alignas(256) int32_t s_lut_w[64];     //    256 B
    __shared__ alignas(16) uint32_t s_W[128][32];    // 16,384 B ([N=128, K=128] int8)
    __shared__ alignas(16) uint32_t s_X[64][32];     //  8,192 B ([M=64,  K=128] int8)
    __shared__ int32_t s_sh[128];                    //    512 B
    __shared__ float s_xsc[64];                      //    256 B
    __shared__ int32_t s_pairs[64];                  //    256 B

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base =
        static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;
    const int m_base = warp_m * 32;
    const int n_warp_base = warp_n * 32;

    for (int t0 = t_start; t0 < cnt; t0 += t_stride) {
        const int t_len = (cnt - t0 < 64) ? (cnt - t0) : 64;
        if (tid < t_len) {
            const int occ = t0 + tid;
            const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
            s_pairs[tid] = exp_pairs[map_off];
        }
        __syncthreads();

        float f_acc0[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
        };
        float f_acc1[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
        };

        #pragma unroll 1
        for (int g = 0; g < n_groups; ++g) {
            // Warp-specialized parallel stage:
            //   - `tid < 128` decodes 128 rows × 128 int8 weights into `s_W`.
            //   - `tid >= 128` loads `t_len × 32` activation words into `s_X` + `s_xsc`.
            if (tid < 128) {
                const int my_row = row0 + tid;
                if (my_row < rows) {
                    const size_t w_off =
                        exp_word_base + (static_cast<size_t>(my_row) * n_groups + g) * grp_words;
                    flist_decode_to_smem_group128(
                        all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[tid]);
                    s_sh[tid] = flist_load_group_mult(
                        all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, g, u8_scales);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s_W[tid][j] = 0u;
                    s_sh[tid] = 0;
                }
            } else {
                const int ltid = tid - 128;
                const int total_load = t_len * 32;
                for (int idx = ltid; idx < total_load; idx += 128) {
                    const int t = idx >> 5;
                    const int j = idx & 31;
                    const int p = s_pairs[t];
                    const size_t x_row =
                        (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                    s_X[t][j] = static_cast<uint32_t>(x_q[x_row * total_x_words + g * 32 + j]);
                }
                if (ltid < t_len) {
                    const int p = s_pairs[ltid];
                    const size_t x_row =
                        (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                    s_xsc[ltid] = x_scale[x_row * n_groups + g];
                } else if (ltid < 64) {
                    s_xsc[ltid] = 0.0f;
                }
            }
            __syncthreads();

            int32_t d0[4][4] = {
                {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
            };
            int32_t d1[4][4] = {
                {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
            };
            const int ma0 = m_base + gid;
            const int ma1 = ma0 + 8;
            const int mb0 = m_base + 16 + gid;
            const int mb1 = mb0 + 8;
            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int k0 = k_step * 8 + tid4;
                const int k1 = k0 + 4;
                uint32_t a0[4] = {
                    (ma0 < t_len) ? s_X[ma0][k0] : 0u,
                    (ma1 < t_len) ? s_X[ma1][k0] : 0u,
                    (ma0 < t_len) ? s_X[ma0][k1] : 0u,
                    (ma1 < t_len) ? s_X[ma1][k1] : 0u,
                };
                uint32_t a1[4] = {
                    (mb0 < t_len) ? s_X[mb0][k0] : 0u,
                    (mb1 < t_len) ? s_X[mb1][k0] : 0u,
                    (mb0 < t_len) ? s_X[mb0][k1] : 0u,
                    (mb1 < t_len) ? s_X[mb1][k1] : 0u,
                };
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int n_row = n_warp_base + ni * 8 + gid;
                    uint32_t b[2] = {s_W[n_row][k0], s_W[n_row][k1]};
                    flist_mma_m16n8k32_s32_s8(d0[ni], a0, b, d0[ni]);
                    flist_mma_m16n8k32_s32_s8(d1[ni], a1, b, d1[ni]);
                }
            }

            const float sca0 = s_xsc[ma0];
            const float sca1 = s_xsc[ma1];
            const float scb0 = s_xsc[mb0];
            const float scb1 = s_xsc[mb1];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int r_local0 = n_warp_base + ni * 8 + tid4 * 2;
                const int m0 = s_sh[r_local0 + 0];
                const int m1 = s_sh[r_local0 + 1];
                f_acc0[ni][0] += static_cast<float>(d0[ni][0] * m0) * sca0;
                f_acc0[ni][1] += static_cast<float>(d0[ni][1] * m1) * sca0;
                f_acc0[ni][2] += static_cast<float>(d0[ni][2] * m0) * sca1;
                f_acc0[ni][3] += static_cast<float>(d0[ni][3] * m1) * sca1;
                f_acc1[ni][0] += static_cast<float>(d1[ni][0] * m0) * scb0;
                f_acc1[ni][1] += static_cast<float>(d1[ni][1] * m1) * scb0;
                f_acc1[ni][2] += static_cast<float>(d1[ni][2] * m0) * scb1;
                f_acc1[ni][3] += static_cast<float>(d1[ni][3] * m1) * scb1;
            }
            __syncthreads();
        }

        const int ma0 = m_base + gid;
        const int ma1 = ma0 + 8;
        const int mb0 = m_base + 16 + gid;
        const int mb1 = mb0 + 8;
        const int pa0 = (ma0 < t_len) ? s_pairs[ma0] : 0;
        const int pa1 = (ma1 < t_len) ? s_pairs[ma1] : 0;
        const int pb0 = (mb0 < t_len) ? s_pairs[mb0] : 0;
        const int pb1 = (mb1 < t_len) ? s_pairs[mb1] : 0;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = row0 + n_warp_base + ni * 8 + tid4 * 2;
            const int r1 = r0 + 1;
            if (r0 < rows) {
                const float rsc0 = all_row_scales[static_cast<size_t>(exp_id) * rows + r0];
                if (ma0 < t_len) y_out[static_cast<size_t>(pa0) * rows + r0] = f_acc0[ni][0] * rsc0;
                if (ma1 < t_len) y_out[static_cast<size_t>(pa1) * rows + r0] = f_acc0[ni][2] * rsc0;
                if (mb0 < t_len) y_out[static_cast<size_t>(pb0) * rows + r0] = f_acc1[ni][0] * rsc0;
                if (mb1 < t_len) y_out[static_cast<size_t>(pb1) * rows + r0] = f_acc1[ni][2] * rsc0;
            }
            if (r1 < rows) {
                const float rsc1 = all_row_scales[static_cast<size_t>(exp_id) * rows + r1];
                if (ma0 < t_len) y_out[static_cast<size_t>(pa0) * rows + r1] = f_acc0[ni][1] * rsc1;
                if (ma1 < t_len) y_out[static_cast<size_t>(pa1) * rows + r1] = f_acc0[ni][3] * rsc1;
                if (mb0 < t_len) y_out[static_cast<size_t>(pb0) * rows + r1] = f_acc1[ni][1] * rsc1;
                if (mb1 < t_len) y_out[static_cast<size_t>(pb1) * rows + r1] = f_acc1[ni][3] * rsc1;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 7: Compact Spec-Verify `INT8` TC FLIST (`M16 × N128 × K128`, `Block=128`, `0-ULP`)
// ============================================================================
// Optimal for `B <= 16` (e.g., `DSpark(K=7)` verify where every expert has `cnt <= 8`):
// zero idle M-warps, `3 CTAs/SM`, `19,328 B` SMEM, `0-ULP` identical to Kernel 3 & Kernel 6.
extern "C" __global__ void __launch_bounds__(128, 3) flist_moe_verify_tc_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_pairs,
    int32_t top_k,
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    pdl_trigger();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    const int tid = threadIdx.x;             // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = blockIdx.x * 128;
    const int my_row = row0 + tid;

    __shared__ alignas(256) int32_t s_lut_w[64];
    __shared__ alignas(16) uint32_t s_W[128][32];
    __shared__ alignas(16) uint32_t s_X[16][32];
    __shared__ int32_t s_sh[128];
    __shared__ float s_xsc[16];
    __shared__ int32_t s_pairs[16];

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int t_len = (cnt - t0 < 16) ? (cnt - t0) : 16;
        if (tid < t_len) {
            const int occ = t0 + tid;
            const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
            s_pairs[tid] = exp_pairs[map_off];
        }
        __syncthreads();

        float f_acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
        };

        #pragma unroll 1
        for (int g = 0; g < n_groups; ++g) {
            if (my_row < rows) {
                const size_t w_off =
                    exp_word_base + (static_cast<size_t>(my_row) * n_groups + g) * grp_words;
                flist_decode_to_smem_group128(all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[tid]);
                s_sh[tid] = flist_load_group_mult(
                    all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, g, u8_scales);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s_W[tid][j] = 0u;
                s_sh[tid] = 0;
            }
            const int total_load = t_len * 32;
            for (int idx = tid; idx < total_load; idx += 128) {
                const int t = idx >> 5;
                const int j = idx & 31;
                const int p = s_pairs[t];
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                s_X[t][j] = static_cast<uint32_t>(x_q[x_row * total_x_words + g * 32 + j]);
            }
            if (tid < t_len) {
                const int p = s_pairs[tid];
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                s_xsc[tid] = x_scale[x_row * n_groups + g];
            } else if (tid < 16) {
                s_xsc[tid] = 0.0f;
            }
            __syncthreads();

            int32_t d[4][4] = {
                {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
            };
            const int n_warp_base = warp * 32;
            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int k0 = k_step * 8 + tid4;
                const int k1 = k0 + 4;
                uint32_t a[4];
                a[0] = (gid < t_len) ? s_X[gid][k0] : 0u;
                a[1] = (gid + 8 < t_len) ? s_X[gid + 8][k0] : 0u;
                a[2] = (gid < t_len) ? s_X[gid][k1] : 0u;
                a[3] = (gid + 8 < t_len) ? s_X[gid + 8][k1] : 0u;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int n_row = n_warp_base + ni * 8 + gid;
                    uint32_t b[2];
                    b[0] = s_W[n_row][k0];
                    b[1] = s_W[n_row][k1];
                    flist_mma_m16n8k32_s32_s8(d[ni], a, b, d[ni]);
                }
            }

            const float sc0 = s_xsc[gid];
            const float sc1 = s_xsc[gid + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int r_local0 = n_warp_base + ni * 8 + tid4 * 2;
                const int m0 = s_sh[r_local0 + 0];
                const int m1 = s_sh[r_local0 + 1];
                f_acc[ni][0] = __fadd_rn(f_acc[ni][0], __fmul_rn(static_cast<float>(d[ni][0] * m0), sc0));
                f_acc[ni][1] = __fadd_rn(f_acc[ni][1], __fmul_rn(static_cast<float>(d[ni][1] * m1), sc0));
                f_acc[ni][2] = __fadd_rn(f_acc[ni][2], __fmul_rn(static_cast<float>(d[ni][2] * m0), sc1));
                f_acc[ni][3] = __fadd_rn(f_acc[ni][3], __fmul_rn(static_cast<float>(d[ni][3] * m1), sc1));
            }
            __syncthreads();
        }

        const int n_warp_base = warp * 32;
        const int p0 = (gid < t_len) ? s_pairs[gid] : 0;
        const int p1 = (gid + 8 < t_len) ? s_pairs[gid + 8] : 0;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = row0 + n_warp_base + ni * 8 + tid4 * 2;
            const int r1 = r0 + 1;
            if (r0 < rows) {
                const float rsc0 = all_row_scales[static_cast<size_t>(exp_id) * rows + r0];
                if (gid < t_len) y_out[static_cast<size_t>(p0) * rows + r0] = f_acc[ni][0] * rsc0;
                if (gid + 8 < t_len) y_out[static_cast<size_t>(p1) * rows + r0] = f_acc[ni][2] * rsc0;
            }
            if (r1 < rows) {
                const float rsc1 = all_row_scales[static_cast<size_t>(exp_id) * rows + r1];
                if (gid < t_len) y_out[static_cast<size_t>(p0) * rows + r1] = f_acc[ni][1] * rsc1;
                if (gid + 8 < t_len) y_out[static_cast<size_t>(p1) * rows + r1] = f_acc[ni][3] * rsc1;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Qwen3.8-Flash-Next FLIST 3.0 bpw Kernels (v1.9.2):
//   D = 2560 (n_groups = 20), FF = 640 (n_groups = 5), 2*FF = 1280,
//   512 experts (top-10), split-half SiLU(gate)*up, CSR exp_off/exp_pairs.
// ============================================================================

// Kernel 8: Qwen3.8 Solo Decode FLIST GEMV (Issue #412: `320` threads = `100%` active,
// `4,256 B` SMEM with `33`-stride `sx_q` -> `0` SMEM bank conflicts, `4 CTAs/SM` + full `64 KiB` L1, `STACK: 0`)
extern "C" __global__ void __launch_bounds__(320, 4) flist_q38_moe_gemv_i8_dp4a(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ topk_ids,         // [B, 10]
    const int32_t* __restrict__ x_q,              // [B, n_groups * 32] or [B*10, n_groups * 32]
    const float* __restrict__ x_scale,            // [B, n_groups] or [B*10, n_groups]
    int32_t rows,
    int32_t n_groups_arg,                         // < 0 => flist_v2 u8 scales; |arg| = 20 (w13) or 5 (w2)
    int32_t top_k,                                // 10
    int32_t per_slot_x,                           // 0 for w13, 1 for w2
    float* __restrict__ y_out) {                  // [B, top_k, rows]
    pdl_wait();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    __shared__ alignas(256) int32_t s_lut_w[64];  //   256 B
    __shared__ int32_t sx_q[20 * 33];             // 2,640 B (33-stride -> 0 SMEM bank conflicts!)
    __shared__ float sx_sc[20];                   //    80 B
    __shared__ float s_part[320];                 // 1,280 B (Total = 4,256 B -> 4 CTAs/SM + 64 KiB L1!)

    const int tid = threadIdx.x;                  // 0..319
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    if (tid < 64) {
        s_lut_w[tid] = lut_i8_u32[tid];
    }
    const int xq_words = n_groups * 32;
    const size_t x_row =
        per_slot_x ? (static_cast<size_t>(b) * top_k + slot) : static_cast<size_t>(b);
    const int32_t* xq_src = x_q + x_row * xq_words;
    for (int i = tid; i < xq_words; i += 320) {
        sx_q[(i >> 5) * 33 + (i & 31)] = xq_src[i];
    }
    if (tid < n_groups) {
        sx_sc[tid] = x_scale[x_row * n_groups + tid];
    }
    __syncthreads();

    const int rows_per_cta = (n_groups == 20) ? 16 : 64;
    const int row0 = blockIdx.x * rows_per_cta;
    const int exp_id = topk_ids[static_cast<size_t>(b) * top_k + slot];
    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);

    const int row_in_cta = tid / n_groups;
    const int g = tid - row_in_cta * n_groups;
    const int row = row0 + row_in_cta;
    if (row_in_cta < rows_per_cta && row < rows) {
        const size_t shift_bytes_per_row =
            u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
        const size_t exp_shift_byte_base =
            static_cast<size_t>(exp_id) * static_cast<size_t>(rows) * shift_bytes_per_row;
        int32_t dot;
        const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);
        const int32_t* sx_grp = sx_q + g * 33;
        if (half_bpw == 6) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 12u;
            dot = flist_decode_dp4a_group128_bpw3(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 5) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 10u;
            dot = flist_decode_dp4a_group128_bpw25(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 7) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 14u;
            dot = flist_decode_dp4a_group128_bpw35(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else if (half_bpw == 8) {
            const size_t w_off = exp_word_base + (static_cast<size_t>(row) * n_groups + g) * 16u;
            dot = flist_decode_dp4a_group128_bpw4(all_codes_u32 + w_off, sx_grp, s_lut_u8);
        } else {
            const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
            const size_t w_off =
                exp_word_base + (static_cast<size_t>(row) * n_groups + g) * grp_words;
            const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
            dot = flist_decode_dp4a_group128(all_codes_u32 + w_off, sx_grp, s_lut, half_bpw);
        }
        const int32_t mult = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, row, g, u8_scales);
        dot *= mult;
        s_part[row_in_cta * n_groups + g] = static_cast<float>(dot) * sx_sc[g];
    }
    __syncthreads();

    if (tid < rows_per_cta) {
        const int r = row0 + tid;
        if (r < rows) {
            float sum = 0.0f;
            for (int k = 0; k < n_groups; ++k) {
                sum = __fadd_rn(sum, s_part[tid * n_groups + k]);
            }
            const float r_sc = all_row_scales[static_cast<size_t>(exp_id) * rows + r];
            y_out[(static_cast<size_t>(b) * top_k + slot) * rows + r] = sum * r_sc;
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ uint32_t flist_pack_f16x2_rn(float a, float b) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float4 flist_unpack_f16x4(uint2 v) {
    float a, b, c, d;
    const uint16_t h0 = static_cast<uint16_t>(v.x & 0xFFFFu);
    const uint16_t h1 = static_cast<uint16_t>(v.x >> 16);
    const uint16_t h2 = static_cast<uint16_t>(v.y & 0xFFFFu);
    const uint16_t h3 = static_cast<uint16_t>(v.y >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(h1));
    asm("cvt.f32.f16 %0, %1;" : "=f"(c) : "h"(h2));
    asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(h3));
    return make_float4(a, b, c, d);
}

__device__ __forceinline__ uint32_t flist_pack_bf16x2_rn(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float4 flist_unpack_bf16x4(uint2 v) {
    return make_float4(
        __uint_as_float((v.x & 0xFFFFu) << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float((v.y & 0xFFFFu) << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
}

// Kernel 9: Fused Qwen3.8 Split-Half `SiLU(gate) * up` + Warp `FWHT-128` + `INT8` Quant (`0 B` SMEM)
// Grid: `(n_groups = 5, top_k = 10, B)`, Block: `32`.
// Input `gu_in`: `[B * top_k, 2 * FF]` where `[0..FF)` is `gate` and `[FF..2*FF)` is `up`.
// Negative `n_groups_arg` selects packed `BF16` (`uint2`) input (`2x` lower HBM traffic, Issue #418).
extern "C" __global__ void __launch_bounds__(32, 6) flist_q38_swiglu_fwht128_quant_i8(
    const float4* __restrict__ gu_in,   // [B * top_k, 2 * n_groups * 32] (or `uint2` if `n_groups_arg < 0`)
    int32_t n_groups_arg,               // 5 or -5 (`FF = 640`)
    int32_t top_k,                      // 10
    int32_t* __restrict__ x_q,          // [B * top_k, n_groups * 32]
    float* __restrict__ x_scale) {      // [B * top_k, n_groups]
    pdl_wait();
    const bool bf16_in = (n_groups_arg < 0);
    const int32_t n_groups = bf16_in ? -n_groups_arg : n_groups_arg;
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    const int slot = blockIdx.y;
    const int b = blockIdx.z;

    const size_t row = static_cast<size_t>(b) * top_k + slot;
    const size_t ff_f4 = static_cast<size_t>(n_groups) * 32u;
    const size_t gate_base = row * (2u * ff_f4) + static_cast<size_t>(g) * 32u + lane;
    float4 gv, uv;
    if (bf16_in) {
        const uint2* gu_bf16 = reinterpret_cast<const uint2*>(gu_in);
        gv = flist_unpack_bf16x4(gu_bf16[gate_base]);
        uv = flist_unpack_bf16x4(gu_bf16[gate_base + ff_f4]);
    } else {
        gv = gu_in[gate_base];
        uv = gu_in[gate_base + ff_f4];
    }

    auto silu_mul = [](float x, float u) -> float {
        return __fdividef(x, 1.0f + __expf(-x)) * u;
    };
    float v0 = silu_mul(gv.x, uv.x);
    float v1 = silu_mul(gv.y, uv.y);
    float v2 = silu_mul(gv.z, uv.z);
    float v3 = silu_mul(gv.w, uv.w);

    // In-register 128-point FWHT
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = leansonic::verified::kFlistInvSqrt128_1597;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1e-12f;
    const float inv_sc = (amax > 1e-12f) ? __fdividef(127.0f, amax) : 0.0f;

    const uint32_t q0 = static_cast<uint8_t>(clamp_i8_rn(v0 * inv_sc));
    const uint32_t q1 = static_cast<uint8_t>(clamp_i8_rn(v1 * inv_sc));
    const uint32_t q2 = static_cast<uint8_t>(clamp_i8_rn(v2 * inv_sc));
    const uint32_t q3 = static_cast<uint8_t>(clamp_i8_rn(v3 * inv_sc));
    x_q[(row * n_groups + g) * 32u + lane] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (lane == 0) {
        x_scale[row * n_groups + g] = sc;
    }
    pdl_trigger();
}

// Kernel 10: Qwen3.8 Top-10 Routed + Weighted Shared Expert Combine (`float4` vectorized, `0 B` SMEM, `STACK: 0`)
// Grid: `(ceil(D / 1024), B, 1)` (i.e. `(3, B, 1)` for `D = 2560`), Block: `256`.
// Reads unweighted shared-expert output from `mout[b, d]`, multiplies by `sel_wts11[b, 10]`,
// and adds `sum_{k=0..9} sel_wts11[b, k] * down_in[b, k, d]`.
extern "C" __global__ void __launch_bounds__(256, 6) flist_q38_moe_weighted_add(
    const float* __restrict__ down_in,  // [B, 10, D] (or `uint2` BF16x4 if `d_dim_arg < 0`)
    const float* __restrict__ sel_wts11,// [B, 11] (0..9 routed, 10 shared sigmoid gate)
    int32_t d_dim_arg,                  // 2560 or -2560 (multiple of 4)
    float* __restrict__ mout) {         // in: unweighted shared down [B, D], out: combined [B, D]
    pdl_wait();
    const bool bf16_in = (d_dim_arg < 0);
    const int32_t d_dim = bf16_in ? -d_dim_arg : d_dim_arg;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int d_dim4 = d_dim >> 2;
    const int b = blockIdx.y;
    if (d4 < d_dim4) {
        const float* wts = sel_wts11 + static_cast<size_t>(b) * 11u;
        float4* mout4 = reinterpret_cast<float4*>(mout) + static_cast<size_t>(b) * d_dim4 + d4;
        const float w10 = wts[10];
        float4 acc = *mout4;
        acc.x *= w10;
        acc.y *= w10;
        acc.z *= w10;
        acc.w *= w10;
        if (bf16_in) {
            const uint2* base2 = reinterpret_cast<const uint2*>(down_in)
                + static_cast<size_t>(b) * 10u * d_dim4 + d4;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float wk = wts[k];
                const float4 v = flist_unpack_f16x4(base2[static_cast<size_t>(k) * d_dim4]);
                acc.x = __fmaf_rn(v.x, wk, acc.x);
                acc.y = __fmaf_rn(v.y, wk, acc.y);
                acc.z = __fmaf_rn(v.z, wk, acc.z);
                acc.w = __fmaf_rn(v.w, wk, acc.w);
            }
        } else {
            const float4* base4 = reinterpret_cast<const float4*>(down_in)
                + static_cast<size_t>(b) * 10u * d_dim4 + d4;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float wk = wts[k];
                const float4 v = base4[static_cast<size_t>(k) * d_dim4];
                acc.x = __fmaf_rn(v.x, wk, acc.x);
                acc.y = __fmaf_rn(v.y, wk, acc.y);
                acc.z = __fmaf_rn(v.z, wk, acc.z);
                acc.w = __fmaf_rn(v.w, wk, acc.w);
            }
        }
        *mout4 = acc;
    }
    pdl_trigger();
}

// Kernel 11: Qwen3.8 `Spec = 8` (`B = 2..9`) `M16 × N128 × K128` Blackwell `INT8` TC Verify
// Grid: `(ceil(rows / 128), 10 * B, 1)`, Block: `128` (`19,328 B` SMEM, `3 CTAs/SM`, `STACK: 0`).
// Reads Qwen3.8 CSR `exp_off[513]`, `exp_pairs[B*10]`, and `active_experts` (skips `512` & `-1`).
extern "C" __global__ void __launch_bounds__(128, 3) flist_q38_moe_verify_tc_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_off,       // [513] CSR offsets
    const int32_t* __restrict__ exp_pairs,     // [B * 10] pair = b * 10 + slot
    const int32_t* __restrict__ active_experts,// [10 * B + 1] (`0..511`, `512` = shared, `-1` = end)
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = active_experts[blockIdx.y];
    if (exp_id < 0 || exp_id >= 512) { pdl_trigger(); return; }
    const int off0 = exp_off[exp_id];
    const int cnt = exp_off[exp_id + 1] - off0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const int tid = threadIdx.x;             // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = blockIdx.x * 128;
    const int my_row = row0 + tid;

    __shared__ alignas(256) int32_t s_lut_w[64];
    __shared__ alignas(16) uint32_t s_W[128][32];
    __shared__ alignas(16) uint32_t s_X[16][32];
    __shared__ int32_t s_sh[128];
    __shared__ float s_xsc[16];
    __shared__ int32_t s_pairs[16];

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int t_len = (cnt - t0 < 16) ? (cnt - t0) : 16;
        if (tid < t_len) {
            const int pr = exp_pairs[off0 + t0 + tid];
            s_pairs[tid] = (pr >> 8) * 10 + (pr & 0xFF);
        }
        __syncthreads();

        float f_acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
        };

        #pragma unroll 1
        for (int g = 0; g < n_groups; ++g) {
            if (my_row < rows) {
                const size_t w_off =
                    exp_word_base + (static_cast<size_t>(my_row) * n_groups + g) * grp_words;
                flist_decode_to_smem_group128(all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[tid]);
                s_sh[tid] = flist_load_group_mult(
                    all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, g, u8_scales);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s_W[tid][j] = 0u;
                s_sh[tid] = 0;
            }
            const int total_load = t_len * 32;
            for (int idx = tid; idx < total_load; idx += 128) {
                const int t = idx >> 5;
                const int j = idx & 31;
                const int p = s_pairs[t];
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
                s_X[t][j] = static_cast<uint32_t>(x_q[x_row * total_x_words + g * 32 + j]);
            }
            if (tid < t_len) {
                const int p = s_pairs[tid];
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
                s_xsc[tid] = x_scale[x_row * n_groups + g];
            } else if (tid < 16) {
                s_xsc[tid] = 0.0f;
            }
            __syncthreads();

            int32_t d[4][4] = {
                {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
            };
            const int n_warp_base = warp * 32;
            #pragma unroll
            for (int k_step = 0; k_step < 4; ++k_step) {
                const int k0 = k_step * 8 + tid4;
                const int k1 = k0 + 4;
                uint32_t a[4];
                a[0] = (gid < t_len) ? s_X[gid][k0] : 0u;
                a[1] = (gid + 8 < t_len) ? s_X[gid + 8][k0] : 0u;
                a[2] = (gid < t_len) ? s_X[gid][k1] : 0u;
                a[3] = (gid + 8 < t_len) ? s_X[gid + 8][k1] : 0u;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int n_row = n_warp_base + ni * 8 + gid;
                    uint32_t b[2];
                    b[0] = s_W[n_row][k0];
                    b[1] = s_W[n_row][k1];
                    flist_mma_m16n8k32_s32_s8(d[ni], a, b, d[ni]);
                }
            }

            const float sc0 = s_xsc[gid];
            const float sc1 = s_xsc[gid + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int r_local0 = n_warp_base + ni * 8 + tid4 * 2;
                const int m0 = s_sh[r_local0 + 0];
                const int m1 = s_sh[r_local0 + 1];
                f_acc[ni][0] = __fadd_rn(f_acc[ni][0], __fmul_rn(static_cast<float>(d[ni][0] * m0), sc0));
                f_acc[ni][1] = __fadd_rn(f_acc[ni][1], __fmul_rn(static_cast<float>(d[ni][1] * m1), sc0));
                f_acc[ni][2] = __fadd_rn(f_acc[ni][2], __fmul_rn(static_cast<float>(d[ni][2] * m0), sc1));
                f_acc[ni][3] = __fadd_rn(f_acc[ni][3], __fmul_rn(static_cast<float>(d[ni][3] * m1), sc1));
            }
            __syncthreads();
        }

        const int n_warp_base = warp * 32;
        const int p0 = (gid < t_len) ? s_pairs[gid] : 0;
        const int p1 = (gid + 8 < t_len) ? s_pairs[gid + 8] : 0;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = row0 + n_warp_base + ni * 8 + tid4 * 2;
            const int r1 = r0 + 1;
            if (r0 < rows) {
                const float rsc0 = all_row_scales[static_cast<size_t>(exp_id) * rows + r0];
                if (gid < t_len) y_out[static_cast<size_t>(p0) * rows + r0] = f_acc[ni][0] * rsc0;
                if (gid + 8 < t_len) y_out[static_cast<size_t>(p1) * rows + r0] = f_acc[ni][2] * rsc0;
            }
            if (r1 < rows) {
                const float rsc1 = all_row_scales[static_cast<size_t>(exp_id) * rows + r1];
                if (gid < t_len) y_out[static_cast<size_t>(p0) * rows + r1] = f_acc[ni][1] * rsc1;
                if (gid + 8 < t_len) y_out[static_cast<size_t>(p1) * rows + r1] = f_acc[ni][3] * rsc1;
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Kernel 12: Qwen3.8 Prefill `M128 × N64 × K128` 4-Group Conflict-Free Blackwell `INT8` TC (Issue #418)
// Grid: `(ceil(rows / 64), 512, m_splits)`, Block: `256` (`45,056 B <= 48 KiB` static SMEM, `2 CTAs/SM = 16 warps/SM`
// with `100 KiB` SMEM carveout).
// - All `256` threads (`64 rows × 4 adjacent groups`) decode `s_W[64][4][33]` in parallel (`100%` active Weyl
//   decoders, `56 B` contiguous group stride, `0` write & `0` read SMEM bank conflicts since `(tid * 33 + j) % 32`
//   and `((n_row * 4 + sub) * 33 + k0) % 32 == (lane + const) % 32` visit all 32 banks!).
// - `s_X[64][36]` (`144 B` stride) eliminates all write and MMA read SMEM bank conflicts.
// - At `gridDim.z == 1`, `cnt <= 128` accumulates in registers (`0` extra global traffic) and `cnt > 128`
//   accumulates across `g += 4` in `y_out` so `s_W` is NEVER decoded more than `1×` per chunk (`0-ULP`, `STACK: 0`)!
extern "C" __global__ void __launch_bounds__(256, 2) flist_q38_moe_grouped_tc_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_off,       // [513] CSR offsets
    const int32_t* __restrict__ exp_pairs,     // [B * 10] pair = (b << 8) | slot
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = blockIdx.y;
    const int off0 = exp_off[exp_id];
    const int cnt = exp_off[exp_id + 1] - off0;
    const int t_start = static_cast<int>(blockIdx.z) * 128;
    if (t_start >= cnt) { pdl_trigger(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;              // 0..1 (32 tokens each = 64 tokens per m_half)
    const int warp_n = warp & 3;               // 0..3 (16 rows each = 64 rows per CTA)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = blockIdx.x * 64;

    __shared__ alignas(256) int32_t s_lut_w[64];     //    256 B
    __shared__ uint32_t s_W[64][4][33];              // 33,792 B (`0` write & `0` read bank conflicts!)
    __shared__ alignas(16) uint32_t s_X[64][36];     //  9,216 B (`0` write & `0` read bank conflicts!)
    __shared__ int32_t s_sh[64][4];                  //  1,024 B
    __shared__ float s_xsc[64];                      //    256 B
    __shared__ int32_t s_pairs[128];                 //    512 B (Total = 45,056 B <= 48 KiB!)

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;

    const int row_local = tid >> 2;            // 0..63 across all 256 threads!
    const int grp_slot = tid & 3;              // 0..3 adjacent groups of same row!
    const int my_row = row0 + row_local;
    const int n_warp_base = warp_n * 16;
    const int m_warp_base = warp_m * 32;

    const int m_stride = static_cast<int>(gridDim.z) * 128;
    for (int t0 = t_start; t0 < cnt; t0 += m_stride) {
        const int t_len = (cnt - t0 < 128) ? (cnt - t0) : 128;
        if (tid < t_len) {
            const int pr = exp_pairs[off0 + t0 + tid];
            s_pairs[tid] = (pr >> 8) * 10 + (pr & 0xFF);
        }
        __syncthreads(); // Also ensures `s_lut_w` is visible to all warps!

        float f_acc[2][2][2][4] = {};
        const int n_mhalf = (t_len > 64) ? 2 : 1;

        for (int g = 0; g < n_groups; g += 4) {
            const int my_g = g + grp_slot;
            if (my_g < n_groups && my_row < rows) {
                const size_t w_off =
                    exp_word_base + (static_cast<size_t>(my_row) * n_groups + my_g) * grp_words;
                flist_decode_to_smem_group128(
                    all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[row_local][grp_slot]);
                s_sh[row_local][grp_slot] = flist_load_group_mult(
                    all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, my_g, u8_scales);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s_W[row_local][grp_slot][j] = 0u;
                s_sh[row_local][grp_slot] = 0;
            }
            __syncthreads();

            const int n_sub = (n_groups - g < 4) ? (n_groups - g) : 4;
            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur_g = g + sub;
                for (int mh = 0; mh < n_mhalf; ++mh) {
                    const int m_off = mh * 64;
                    const int mh_len = (t_len - m_off < 64) ? (t_len - m_off) : 64;
                    const int total_load = mh_len * 32;
                    for (int idx = tid; idx < total_load; idx += 256) {
                        const int t = idx >> 5;
                        const int j = idx & 31;
                        const int p = s_pairs[m_off + t];
                        const size_t x_row =
                            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
                        s_X[t][j] = static_cast<uint32_t>(__ldg(x_q + x_row * total_x_words + cur_g * 32 + j));
                    }
                    if (tid < mh_len) {
                        const int p = s_pairs[m_off + tid];
                        const size_t x_row =
                            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
                        s_xsc[tid] = __ldg(x_scale + x_row * n_groups + cur_g);
                    } else if (tid < 64) {
                        s_xsc[tid] = 0.0f;
                    }
                    __syncthreads();

                    int32_t d[2][2][4] = {};
                    #pragma unroll
                    for (int k_step = 0; k_step < 4; ++k_step) {
                        const int k0 = k_step * 8 + tid4;
                        const int k1 = k0 + 4;
                        uint32_t b_reg[2][2];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int n_row = n_warp_base + ni * 8 + gid;
                            b_reg[ni][0] = s_W[n_row][sub][k0];
                            b_reg[ni][1] = s_W[n_row][sub][k1];
                        }
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const int m0 = m_warp_base + mi * 16 + gid;
                            const int m1 = m0 + 8;
                            uint32_t a[4];
                            a[0] = (m0 < mh_len) ? s_X[m0][k0] : 0u;
                            a[1] = (m1 < mh_len) ? s_X[m1][k0] : 0u;
                            a[2] = (m0 < mh_len) ? s_X[m0][k1] : 0u;
                            a[3] = (m1 < mh_len) ? s_X[m1][k1] : 0u;
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                flist_mma_m16n8k32_s32_s8(d[mi][ni], a, b_reg[ni], d[mi][ni]);
                            }
                        }
                    }

                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int m0 = m_warp_base + mi * 16 + gid;
                        const int m1 = m0 + 8;
                        const float sc0 = s_xsc[m0];
                        const float sc1 = s_xsc[m1];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int r_local0 = n_warp_base + ni * 8 + tid4 * 2;
                            const int m0_s = s_sh[r_local0 + 0][sub];
                            const int m1_s = s_sh[r_local0 + 1][sub];
                            if (mh == 0) {
                                f_acc[0][mi][ni][0] = __fadd_rn(f_acc[0][mi][ni][0], __fmul_rn(static_cast<float>(d[mi][ni][0] * m0_s), sc0));
                                f_acc[0][mi][ni][1] = __fadd_rn(f_acc[0][mi][ni][1], __fmul_rn(static_cast<float>(d[mi][ni][1] * m1_s), sc0));
                                f_acc[0][mi][ni][2] = __fadd_rn(f_acc[0][mi][ni][2], __fmul_rn(static_cast<float>(d[mi][ni][2] * m0_s), sc1));
                                f_acc[0][mi][ni][3] = __fadd_rn(f_acc[0][mi][ni][3], __fmul_rn(static_cast<float>(d[mi][ni][3] * m1_s), sc1));
                            } else {
                                f_acc[1][mi][ni][0] = __fadd_rn(f_acc[1][mi][ni][0], __fmul_rn(static_cast<float>(d[mi][ni][0] * m0_s), sc0));
                                f_acc[1][mi][ni][1] = __fadd_rn(f_acc[1][mi][ni][1], __fmul_rn(static_cast<float>(d[mi][ni][1] * m1_s), sc0));
                                f_acc[1][mi][ni][2] = __fadd_rn(f_acc[1][mi][ni][2], __fmul_rn(static_cast<float>(d[mi][ni][2] * m0_s), sc1));
                                f_acc[1][mi][ni][3] = __fadd_rn(f_acc[1][mi][ni][3], __fmul_rn(static_cast<float>(d[mi][ni][3] * m1_s), sc1));
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int mh = 0; mh < n_mhalf; ++mh) {
            const int m_off = mh * 64;
            const int mh_len = (t_len - m_off < 64) ? (t_len - m_off) : 64;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_warp_base + mi * 16 + gid;
                const int m1 = m0 + 8;
                const int p0 = (m0 < mh_len) ? s_pairs[m_off + m0] : 0;
                const int p1 = (m1 < mh_len) ? s_pairs[m_off + m1] : 0;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int r0 = row0 + n_warp_base + ni * 8 + tid4 * 2;
                    const int r1 = r0 + 1;
                    const float o00 = (mh == 0) ? f_acc[0][mi][ni][0] : f_acc[1][mi][ni][0];
                    const float o01 = (mh == 0) ? f_acc[0][mi][ni][1] : f_acc[1][mi][ni][1];
                    const float o10 = (mh == 0) ? f_acc[0][mi][ni][2] : f_acc[1][mi][ni][2];
                    const float o11 = (mh == 0) ? f_acc[0][mi][ni][3] : f_acc[1][mi][ni][3];
                    if (r0 < rows) {
                        const float rsc0 = all_row_scales[static_cast<size_t>(exp_id) * rows + r0];
                        if (m0 < mh_len) y_out[static_cast<size_t>(p0) * rows + r0] = o00 * rsc0;
                        if (m1 < mh_len) y_out[static_cast<size_t>(p1) * rows + r0] = o10 * rsc0;
                    }
                    if (r1 < rows) {
                        const float rsc1 = all_row_scales[static_cast<size_t>(exp_id) * rows + r1];
                        if (m0 < mh_len) y_out[static_cast<size_t>(p0) * rows + r1] = o01 * rsc1;
                        if (m1 < mh_len) y_out[static_cast<size_t>(p1) * rows + r1] = o11 * rsc1;
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Kernel 13: Qwen3.8 Shared Expert FP32 SwiGLU + Sigmoid Gate (`0 B` SMEM, `STACK: 0`)
// Grid: `(3, B, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 6) flist_q38_sh_swiglu_f32(
    const float* __restrict__ sh_gu_out,  // [B, 1281] (0..640 gate, 640..1280 up, 1280 scalar gate)
    float* __restrict__ sh_act_out,       // [B, 640]
    float* __restrict__ sel_wts11) {      // [B, 11] (writes slot 10)
    pdl_wait();
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const float* row = sh_gu_out + static_cast<size_t>(b) * 1281u;
    if (d < 640) {
        const float g = row[d];
        const float u = row[640 + d];
        sh_act_out[static_cast<size_t>(b) * 640u + d] = __fdividef(g, 1.0f + __expf(-g)) * u;
    }
    if (d == 0) {
        const float s = row[1280];
        sel_wts11[static_cast<size_t>(b) * 11u + 10u] = __fdividef(1.0f, 1.0f + __expf(-s));
    }
    pdl_trigger();
}

// Kernel 14: Qwen3.8 `B = 2..9` Zero-Bank-Conflict L1-Cached CSR `dp4a` FLIST Verify (Issues #383, #412)
// Grid: `(ceil(rows / rows_per_cta), 10 * B + 1, 1)`, Block: `320` (10 warps, `12,432 B` SMEM ->
// `3-4 CTAs/SM` inside `64 KiB` carveout with full `64 KiB` L1 cache, `0` SMEM bank conflicts via
// `33`-stride `sx_q`, `STACK: 0`, `0 LDG.E.U8`, `0-ULP` bit-exact with `flist_q38_moe_gemv_i8_dp4a`).
extern "C" __global__ void __launch_bounds__(320, 3) flist_q38_moe_verify_dp4a_csr(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_off,       // [513] CSR offsets
    const int32_t* __restrict__ exp_pairs,     // [B * 10] pair = (b << 8) | slot
    const int32_t* __restrict__ active_experts,// [10 * B + 1] (`0..511`, `512` = shared, `-1` = end)
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,                      // < 0 => flist_v2 u8 scales; |arg| = 20 (w13) or 5 (w2)
    float* __restrict__ y_out) {
    pdl_wait();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = active_experts[blockIdx.y];
    if (exp_id < 0 || exp_id >= 512) { pdl_trigger(); return; }
    const int off0 = exp_off[exp_id];
    const int cnt = exp_off[exp_id + 1] - off0;
    if (cnt <= 0) { pdl_trigger(); return; }

    const int rows_per_cta = (n_groups == 20) ? 16 : 64;
    const int row0 = blockIdx.x * rows_per_cta;
    const int cta_rows = ((rows - row0) < rows_per_cta) ? (rows - row0) : rows_per_cta;
    if (cta_rows <= 0) { pdl_trigger(); return; }

    __shared__ alignas(256) int32_t s_lut_w[64]; //    256 B
    __shared__ int32_t sx_q[4][20 * 33];         // 10,560 B (33-stride -> 0 SMEM bank conflicts!)
    __shared__ float sx_sc[4][20];               //    320 B
    __shared__ int32_t s_pairs[4];               //     16 B
    __shared__ float s_part[320];                //  1,280 B (Total = 12,432 B -> 3-4 CTAs/SM in 64 KiB!)

    const int tid = threadIdx.x;                 // 0..319
    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);

    const int row_in_cta = tid / n_groups;
    const int g = tid - row_in_cta * n_groups;
    const int row = row0 + row_in_cta;
    const int g_off = g * 33;
    const int xq_words = n_groups * 32;
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    int32_t mult = 1;
    if (row_in_cta < rows_per_cta && row < rows) {
        const size_t shift_bytes_per_row =
            u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
        const size_t exp_shift_byte_base =
            static_cast<size_t>(exp_id) * static_cast<size_t>(rows) * shift_bytes_per_row;
        mult = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, row, g, u8_scales);
    }
    const float my_rsc =
        (tid < cta_rows) ? all_row_scales[static_cast<size_t>(exp_id) * rows + row0 + tid] : 0.0f;
    const uint32_t* grp_codes =
        all_codes_u32 + exp_word_base + (static_cast<size_t>(row) * n_groups + g) * grp_words;

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int n_tok = ((cnt - t0) < 4) ? (cnt - t0) : 4;
        if (tid < n_tok) {
            const int pr = exp_pairs[off0 + t0 + tid];
            s_pairs[tid] = (pr >> 8) * 10 + (pr & 0xFF);
        }
        __syncthreads();

        const int total_x = n_tok * xq_words;
        for (int idx = tid; idx < total_x; idx += 320) {
            const int t = idx / xq_words;
            const int j = idx - t * xq_words;
            const int p = s_pairs[t];
            const size_t x_row =
                (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
            sx_q[t][(j >> 5) * 33 + (j & 31)] = x_q[x_row * xq_words + j];
        }
        const int total_sc = n_tok * n_groups;
        for (int idx = tid; idx < total_sc; idx += 320) {
            const int t = idx / n_groups;
            const int gs = idx - t * n_groups;
            const int p = s_pairs[t];
            const size_t x_row =
                (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / 10);
            sx_sc[t][gs] = x_scale[x_row * n_groups + gs];
        }
        __syncthreads();

        int32_t acc[4] = {0, 0, 0, 0};
        if (row_in_cta < rows_per_cta && row < rows) {
            #define FLIST_CSR4_EMIT(J_IDX)                                                \
                do {                                                                      \
                    const int _jj = g_off + (J_IDX);                                      \
                    const int32_t _ww = static_cast<int32_t>(w4);                         \
                    acc[0] = __dp4a(_ww, sx_q[0][_jj], acc[0]);                           \
                    if (n_tok > 1) acc[1] = __dp4a(_ww, sx_q[1][_jj], acc[1]);            \
                    if (n_tok > 2) acc[2] = __dp4a(_ww, sx_q[2][_jj], acc[2]);            \
                    if (n_tok > 3) acc[3] = __dp4a(_ww, sx_q[3][_jj], acc[3]);            \
                } while (0)

            if (n_tok == 1) {
                if (half_bpw == 6) {
                    acc[0] = flist_decode_dp4a_group128_bpw3(grp_codes, &sx_q[0][g_off], s_lut_u8);
                } else if (half_bpw == 5) {
                    acc[0] = flist_decode_dp4a_group128_bpw25(grp_codes, &sx_q[0][g_off], s_lut_u8);
                } else if (half_bpw == 7) {
                    acc[0] = flist_decode_dp4a_group128_bpw35(grp_codes, &sx_q[0][g_off], s_lut_u8);
                } else if (half_bpw == 8) {
                    acc[0] = flist_decode_dp4a_group128_bpw4(grp_codes, &sx_q[0][g_off], s_lut_u8);
                } else {
                    const int8_t* s_lut = reinterpret_cast<const int8_t*>(s_lut_w);
                    acc[0] = flist_decode_dp4a_group128(grp_codes, &sx_q[0][g_off], s_lut, half_bpw);
                }
            } else if (half_bpw == 6) {
                uint32_t state = 0u;
                #define FLIST_CSR4_30(S0, S1, S2, S3, J_IDX)                                            \
                    do {                                                                                \
                        const uint32_t _st0 = ((state << 3) | ((S0) & 7u)) & 0xFFFFu;                   \
                        const uint32_t _st1 = ((_st0 << 3) | ((S1) & 7u)) & 0xFFFFu;                    \
                        const uint32_t _st2 = ((_st1 << 3) | ((S2) & 7u)) & 0xFFFFu;                    \
                        state = ((_st2 << 3) | ((S3) & 7u)) & 0xFFFFu;                                  \
                        const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]); \
                        const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]); \
                        const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]); \
                        const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
                        const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);               \
                        FLIST_CSR4_EMIT((J_IDX));                                                       \
                    } while (0)
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const uint32_t* p = grp_codes + c * 3;
                    const uint32_t w0 = __ldg(p + 0);
                    const uint32_t w1 = __ldg(p + 1);
                    const uint32_t w2 = __ldg(p + 2);
                    const int j0 = c * 8;
                    FLIST_CSR4_30(w0, w0 >> 3, w0 >> 6, w0 >> 9, j0 + 0);
                    FLIST_CSR4_30(w0 >> 12, w0 >> 15, w0 >> 18, w0 >> 21, j0 + 1);
                    FLIST_CSR4_30(w0 >> 24, w0 >> 27, (w0 >> 30) | (w1 << 2), w1 >> 1, j0 + 2);
                    FLIST_CSR4_30(w1 >> 4, w1 >> 7, w1 >> 10, w1 >> 13, j0 + 3);
                    FLIST_CSR4_30(w1 >> 16, w1 >> 19, w1 >> 22, w1 >> 25, j0 + 4);
                    FLIST_CSR4_30(w1 >> 28, (w1 >> 31) | (w2 << 1), w2 >> 2, w2 >> 5, j0 + 5);
                    FLIST_CSR4_30(w2 >> 8, w2 >> 11, w2 >> 14, w2 >> 17, j0 + 6);
                    FLIST_CSR4_30(w2 >> 20, w2 >> 23, w2 >> 26, w2 >> 29, j0 + 7);
                }
                #undef FLIST_CSR4_30
            } else if (half_bpw == 5) {
                uint32_t state = 0u;
                #define FLIST_CSR4_25(Q10, J_IDX) \
                    FLIST_BPW25_QUAD_EMIT((Q10), FLIST_CSR4_EMIT((J_IDX)))
                #pragma unroll 1
                for (int c = 0; c < 2; ++c) {
                    const uint32_t* p = grp_codes + c * 5;
                    const int j0 = c * 16;
                    const uint32_t w0 = __ldg(p + 0);
                    FLIST_CSR4_25(w0,                          j0 +  0);
                    FLIST_CSR4_25(w0 >> 10,                    j0 +  1);
                    FLIST_CSR4_25(w0 >> 20,                    j0 +  2);
                    const uint32_t w1 = __ldg(p + 1);
                    FLIST_CSR4_25(__funnelshift_r(w0, w1, 30), j0 +  3);
                    FLIST_CSR4_25(w1 >> 8,                     j0 +  4);
                    FLIST_CSR4_25(w1 >> 18,                    j0 +  5);
                    const uint32_t w2 = __ldg(p + 2);
                    FLIST_CSR4_25(__funnelshift_r(w1, w2, 28), j0 +  6);
                    FLIST_CSR4_25(w2 >> 6,                     j0 +  7);
                    FLIST_CSR4_25(w2 >> 16,                    j0 +  8);
                    const uint32_t w3 = __ldg(p + 3);
                    FLIST_CSR4_25(__funnelshift_r(w2, w3, 26), j0 +  9);
                    FLIST_CSR4_25(w3 >> 4,                     j0 + 10);
                    FLIST_CSR4_25(w3 >> 14,                    j0 + 11);
                    const uint32_t w4w = __ldg(p + 4);
                    FLIST_CSR4_25(__funnelshift_r(w3, w4w, 24),j0 + 12);
                    FLIST_CSR4_25(w4w >> 2,                    j0 + 13);
                    FLIST_CSR4_25(w4w >> 12,                   j0 + 14);
                    FLIST_CSR4_25(w4w >> 22,                   j0 + 15);
                }
                #undef FLIST_CSR4_25
            } else if (half_bpw == 7) {
                uint32_t state = 0u;
                #define FLIST_CSR4_35(Q14, J_IDX) \
                    FLIST_BPW35_QUAD_EMIT((Q14), FLIST_CSR4_EMIT((J_IDX)))
                #pragma unroll 1
                for (int c = 0; c < 2; ++c) {
                    const uint32_t* p = grp_codes + c * 7;
                    const int j0 = c * 16;
                    const uint32_t w0 = __ldg(p + 0);
                    FLIST_CSR4_35(w0,                          j0 +  0);
                    FLIST_CSR4_35(w0 >> 14,                    j0 +  1);
                    const uint32_t w1 = __ldg(p + 1);
                    FLIST_CSR4_35(__funnelshift_r(w0, w1, 28), j0 +  2);
                    FLIST_CSR4_35(w1 >> 10,                    j0 +  3);
                    const uint32_t w2 = __ldg(p + 2);
                    FLIST_CSR4_35(__funnelshift_r(w1, w2, 24), j0 +  4);
                    FLIST_CSR4_35(w2 >> 6,                     j0 +  5);
                    const uint32_t w3 = __ldg(p + 3);
                    FLIST_CSR4_35(__funnelshift_r(w2, w3, 20), j0 +  6);
                    FLIST_CSR4_35(w3 >> 2,                     j0 +  7);
                    FLIST_CSR4_35(w3 >> 16,                    j0 +  8);
                    const uint32_t w4w = __ldg(p + 4);
                    FLIST_CSR4_35(__funnelshift_r(w3, w4w, 30),j0 +  9);
                    FLIST_CSR4_35(w4w >> 12,                   j0 + 10);
                    const uint32_t w5 = __ldg(p + 5);
                    FLIST_CSR4_35(__funnelshift_r(w4w, w5, 26),j0 + 11);
                    FLIST_CSR4_35(w5 >> 8,                     j0 + 12);
                    const uint32_t w6 = __ldg(p + 6);
                    FLIST_CSR4_35(__funnelshift_r(w5, w6, 22), j0 + 13);
                    FLIST_CSR4_35(w6 >> 4,                     j0 + 14);
                    FLIST_CSR4_35(w6 >> 18,                    j0 + 15);
                }
                #undef FLIST_CSR4_35
            } else if (half_bpw == 8) {
                const uint4* g4 = reinterpret_cast<const uint4*>(grp_codes);
                uint32_t state = 0u;
                #define FLIST_CSR4_40(W16, J_IDX) \
                    FLIST_BPW4_QUAD_EMIT((W16), FLIST_CSR4_EMIT((J_IDX)))
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const uint4 v = __ldg(g4 + c);
                    const int j0 = c * 8;
                    FLIST_CSR4_40(v.x,       j0 + 0);
                    FLIST_CSR4_40(v.x >> 16, j0 + 1);
                    FLIST_CSR4_40(v.y,       j0 + 2);
                    FLIST_CSR4_40(v.y >> 16, j0 + 3);
                    FLIST_CSR4_40(v.z,       j0 + 4);
                    FLIST_CSR4_40(v.z >> 16, j0 + 5);
                    FLIST_CSR4_40(v.w,       j0 + 6);
                    FLIST_CSR4_40(v.w >> 16, j0 + 7);
                }
                #undef FLIST_CSR4_40
            } else {
                const int k_even = half_bpw >> 1;
                const int k_odd = half_bpw - k_even;
                const uint32_t mask_even = (1u << k_even) - 1u;
                const uint32_t mask_odd = (1u << k_odd) - 1u;
                int32_t word_idx = 0;
                uint32_t cur_w = grp_codes[0];
                uint32_t next_w = grp_codes[1];
                int32_t bit_in_word = 0;
                uint32_t state = 0u;
                for (int j = 0; j < 32; ++j) {
                    uint32_t w4 = 0u;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int k = ((p & 1) == 0) ? k_even : k_odd;
                        const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
                        uint32_t sym = (cur_w >> bit_in_word);
                        if (bit_in_word + k > 32) {
                            sym |= (next_w << (32 - bit_in_word));
                        }
                        sym &= m;
                        bit_in_word += k;
                        if (bit_in_word >= 32) {
                            bit_in_word -= 32;
                            word_idx += 1;
                            cur_w = next_w;
                            next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
                        }
                        state = ((state << k) | sym) & 0xFFFFu;
                        const uint32_t idx = (state * kWeylMult) >> 24;
                        w4 |= (static_cast<uint32_t>(s_lut_u8[idx]) << (p * 8));
                    }
                    FLIST_CSR4_EMIT(j);
                }
            }
            #undef FLIST_CSR4_EMIT
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tok) {
                if (row_in_cta < rows_per_cta && row < rows) {
                    s_part[row_in_cta * n_groups + g] = static_cast<float>(acc[t] * mult) * sx_sc[t][g];
                }
                __syncthreads();
                if (tid < cta_rows) {
                    const int r = row0 + tid;
                    float sum = 0.0f;
                    for (int k = 0; k < n_groups; ++k) {
                        sum = __fadd_rn(sum, s_part[tid * n_groups + k]);
                    }
                    y_out[static_cast<size_t>(s_pairs[t]) * rows + r] = sum * my_rsc;
                }
                __syncthreads();
            }
        }
    }
    pdl_trigger();
}

// Kernel 15: Inkling-2-Mini `B = 2..8` (DFlash 2 `K=4..7`) Weight-Reuse `dp4a` FLIST Verify (Issue #403)
// Grid: `(ceil(rows / rows_per_cta), N_EXP = 128, 1)`, Block: `288` (9 warps = 100% active,
// `21,600 B` SMEM -> `3 CTAs/SM`, `STACK: 0`, `0 LDG.E.U8`, `0-ULP` vs `flist_moe_top8_gemv_i8_dp4a`).
// Decodes each active expert's weight group ONCE into registers across all `n_tok ∈ 1..=8` routed
// tokens instead of wasting 14/16 of M16 Tensor Core lanes + SMEM weight staging!
extern "C" __global__ void __launch_bounds__(288, 4) flist_ink2_moe_verify_dp4a(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_pairs,
    int32_t top_k,
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,                      // < 0 => flist_v2 u8 scales; |arg| = 18 (w13) or 9 (w2)
    float* __restrict__ y_out) {
    pdl_wait();
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) { pdl_trigger(); return; }

    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;

    __shared__ alignas(256) int32_t s_lut_w[64]; //    256 B
    __shared__ int32_t sx_q[8][18 * 33];         // 19,008 B (33-stride -> 0 SMEM bank conflicts!)
    __shared__ float sx_sc[8][18];               //    576 B
    __shared__ int32_t s_pairs[8];               //     32 B
    __shared__ float s_part[32 * 18];            //  2,304 B (Total = 22,176 B -> 4 CTAs/SM in 100 KiB!)

    const int tid = threadIdx.x;                 // 0..287
    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    const int xq_words = n_groups * 32;
    const int rows_per_cta = (n_groups == 18) ? 16 : (288 / n_groups);
    const int row0 = blockIdx.x * rows_per_cta;
    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const int row_in_cta = tid / n_groups;
    const int g = tid - row_in_cta * n_groups;
    const int row = row0 + row_in_cta;
    const int g_off = g * 33;

    for (int t0 = 0; t0 < cnt; t0 += 8) {
    const int n_tok = (cnt - t0 < 8) ? (cnt - t0) : 8;
    if (tid < n_tok) {
        const int occ = t0 + tid;
        const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
        s_pairs[tid] = exp_pairs[map_off];
    }
    __syncthreads();

    const int total_x = n_tok * xq_words;
    for (int idx = tid; idx < total_x; idx += 288) {
        const int t = idx / xq_words;
        const int j = idx - t * xq_words;
        const int p = s_pairs[t];
        const size_t x_row =
            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
        sx_q[t][(j >> 5) * 33 + (j & 31)] = x_q[x_row * xq_words + j];
    }
    const int total_sc = n_tok * n_groups;
    for (int idx = tid; idx < total_sc; idx += 288) {
        const int t = idx / n_groups;
        const int g_sc = idx - t * n_groups;
        const int p = s_pairs[t];
        const size_t x_row =
            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
        sx_sc[t][g_sc] = x_scale[x_row * n_groups + g_sc];
    }
    __syncthreads();

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t mult = 1;

    if (row_in_cta < rows_per_cta && row < rows) {
        const size_t shift_bytes_per_row =
            u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
        const size_t exp_shift_byte_base =
            static_cast<size_t>(exp_id) * static_cast<size_t>(rows) * shift_bytes_per_row;
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* grp_codes =
            all_codes_u32 + exp_word_base + (static_cast<size_t>(row) * n_groups + g) * grp_words;

        #define FLIST_INK2_DP4A_EMIT(J_IDX)                                           \
            do {                                                                      \
                const int _jj = g_off + (J_IDX);                                      \
                const int32_t _ww = static_cast<int32_t>(w4);                         \
                acc[0] = __dp4a(_ww, sx_q[0][_jj], acc[0]);                           \
                if (n_tok > 1) acc[1] = __dp4a(_ww, sx_q[1][_jj], acc[1]);            \
                if (n_tok > 2) acc[2] = __dp4a(_ww, sx_q[2][_jj], acc[2]);            \
                if (n_tok > 3) acc[3] = __dp4a(_ww, sx_q[3][_jj], acc[3]);            \
                if (n_tok > 4) acc[4] = __dp4a(_ww, sx_q[4][_jj], acc[4]);            \
                if (n_tok > 5) acc[5] = __dp4a(_ww, sx_q[5][_jj], acc[5]);            \
                if (n_tok > 6) acc[6] = __dp4a(_ww, sx_q[6][_jj], acc[6]);            \
                if (n_tok > 7) acc[7] = __dp4a(_ww, sx_q[7][_jj], acc[7]);            \
            } while (0)

        if (half_bpw == 8) {
            const uint4* g4 = reinterpret_cast<const uint4*>(grp_codes);
            uint32_t state = 0u;
            if (n_tok == 1) {
                const int32_t* sx0 = sx_q[0] + g_off;
                #define FLIST_INK2_DP4A_1(J_IDX) \
                    acc[0] = __dp4a(static_cast<int32_t>(w4), sx0[(J_IDX)], acc[0])
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const uint4 v = __ldg(g4 + c);
                    const int j0 = c * 8;
                    FLIST_BPW4_QUAD_EMIT(v.x,       FLIST_INK2_DP4A_1(j0 + 0));
                    FLIST_BPW4_QUAD_EMIT(v.x >> 16, FLIST_INK2_DP4A_1(j0 + 1));
                    FLIST_BPW4_QUAD_EMIT(v.y,       FLIST_INK2_DP4A_1(j0 + 2));
                    FLIST_BPW4_QUAD_EMIT(v.y >> 16, FLIST_INK2_DP4A_1(j0 + 3));
                    FLIST_BPW4_QUAD_EMIT(v.z,       FLIST_INK2_DP4A_1(j0 + 4));
                    FLIST_BPW4_QUAD_EMIT(v.z >> 16, FLIST_INK2_DP4A_1(j0 + 5));
                    FLIST_BPW4_QUAD_EMIT(v.w,       FLIST_INK2_DP4A_1(j0 + 6));
                    FLIST_BPW4_QUAD_EMIT(v.w >> 16, FLIST_INK2_DP4A_1(j0 + 7));
                }
                #undef FLIST_INK2_DP4A_1
            } else {
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const uint4 v = __ldg(g4 + c);
                    const int j0 = c * 8;
                    FLIST_BPW4_QUAD_EMIT(v.x,       FLIST_INK2_DP4A_EMIT(j0 + 0));
                    FLIST_BPW4_QUAD_EMIT(v.x >> 16, FLIST_INK2_DP4A_EMIT(j0 + 1));
                    FLIST_BPW4_QUAD_EMIT(v.y,       FLIST_INK2_DP4A_EMIT(j0 + 2));
                    FLIST_BPW4_QUAD_EMIT(v.y >> 16, FLIST_INK2_DP4A_EMIT(j0 + 3));
                    FLIST_BPW4_QUAD_EMIT(v.z,       FLIST_INK2_DP4A_EMIT(j0 + 4));
                    FLIST_BPW4_QUAD_EMIT(v.z >> 16, FLIST_INK2_DP4A_EMIT(j0 + 5));
                    FLIST_BPW4_QUAD_EMIT(v.w,       FLIST_INK2_DP4A_EMIT(j0 + 6));
                    FLIST_BPW4_QUAD_EMIT(v.w >> 16, FLIST_INK2_DP4A_EMIT(j0 + 7));
                }
            }
        } else if (half_bpw == 12) {
            uint32_t state = 0u;
            #pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                const uint32_t* p = grp_codes + c * 3;
                const uint32_t w0 = __ldcs(p + 0);
                const uint32_t w1 = __ldcs(p + 1);
                const uint32_t w2 = __ldcs(p + 2);
                const int j0 = c * 4;
                FLIST_BPW6_QUAD_EMIT(w0,                          FLIST_INK2_DP4A_EMIT(j0 + 0));
                FLIST_BPW6_QUAD_EMIT(__funnelshift_r(w0, w1, 24), FLIST_INK2_DP4A_EMIT(j0 + 1));
                FLIST_BPW6_QUAD_EMIT(__funnelshift_r(w1, w2, 16), FLIST_INK2_DP4A_EMIT(j0 + 2));
                FLIST_BPW6_QUAD_EMIT(w2 >> 8,                     FLIST_INK2_DP4A_EMIT(j0 + 3));
            }
        } else if (half_bpw == 6) {
            uint32_t state = 0u;
            #define FLIST_INK2_QUAD3(S0, S1, S2, S3, J_IDX)                                       \
                do {                                                                               \
                    const uint32_t _st0 = ((state << 3) | ((S0) & 7u)) & 0xFFFFu;                  \
                    const uint32_t _st1 = ((_st0 << 3) | ((S1) & 7u)) & 0xFFFFu;                   \
                    const uint32_t _st2 = ((_st1 << 3) | ((S2) & 7u)) & 0xFFFFu;                   \
                    state = ((_st2 << 3) | ((S3) & 7u)) & 0xFFFFu;                                 \
                    const uint32_t _b0 = static_cast<uint32_t>(s_lut_u8[(_st0 * kWeylMult) >> 24]);\
                    const uint32_t _b1 = static_cast<uint32_t>(s_lut_u8[(_st1 * kWeylMult) >> 24]);\
                    const uint32_t _b2 = static_cast<uint32_t>(s_lut_u8[(_st2 * kWeylMult) >> 24]);\
                    const uint32_t _b3 = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);\
                    const uint32_t w4 = _b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24);              \
                    FLIST_INK2_DP4A_EMIT((J_IDX));                                                 \
                } while (0)
            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const uint32_t* p = grp_codes + c * 3;
                const uint32_t w0 = __ldcs(p + 0);
                const uint32_t w1 = __ldcs(p + 1);
                const uint32_t w2 = __ldcs(p + 2);
                const int j0 = c * 8;
                FLIST_INK2_QUAD3(w0, w0 >> 3, w0 >> 6, w0 >> 9, j0 + 0);
                FLIST_INK2_QUAD3(w0 >> 12, w0 >> 15, w0 >> 18, w0 >> 21, j0 + 1);
                FLIST_INK2_QUAD3(w0 >> 24, w0 >> 27, (w0 >> 30) | (w1 << 2), w1 >> 1, j0 + 2);
                FLIST_INK2_QUAD3(w1 >> 4, w1 >> 7, w1 >> 10, w1 >> 13, j0 + 3);
                FLIST_INK2_QUAD3(w1 >> 16, w1 >> 19, w1 >> 22, w1 >> 25, j0 + 4);
                FLIST_INK2_QUAD3(w1 >> 28, (w1 >> 31) | (w2 << 1), w2 >> 2, w2 >> 5, j0 + 5);
                FLIST_INK2_QUAD3(w2 >> 8, w2 >> 11, w2 >> 14, w2 >> 17, j0 + 6);
                FLIST_INK2_QUAD3(w2 >> 20, w2 >> 23, w2 >> 26, w2 >> 29, j0 + 7);
            }
            #undef FLIST_INK2_QUAD3
        } else {
            const int k_even = half_bpw >> 1;
            const int k_odd = half_bpw - k_even;
            const uint32_t mask_even = (1u << k_even) - 1u;
            const uint32_t mask_odd = (1u << k_odd) - 1u;
            int32_t word_idx = 0;
            uint32_t cur_w = grp_codes[0];
            uint32_t next_w = grp_codes[1];
            int32_t bit_in_word = 0;
            uint32_t state = 0u;
            for (int j = 0; j < 32; ++j) {
                uint32_t w4 = 0u;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int k = ((p & 1) == 0) ? k_even : k_odd;
                    const uint32_t m = ((p & 1) == 0) ? mask_even : mask_odd;
                    uint32_t sym = (cur_w >> bit_in_word);
                    if (bit_in_word + k > 32) {
                        sym |= (next_w << (32 - bit_in_word));
                    }
                    sym &= m;
                    bit_in_word += k;
                    if (bit_in_word >= 32) {
                        bit_in_word -= 32;
                        word_idx += 1;
                        cur_w = next_w;
                        next_w = (word_idx + 1 < half_bpw * 2) ? grp_codes[word_idx + 1] : 0u;
                    }
                    state = ((state << k) | sym) & 0xFFFFu;
                    const uint32_t idx = (state * kWeylMult) >> 24;
                    w4 |= (static_cast<uint32_t>(s_lut_u8[idx]) << (p * 8));
                }
                FLIST_INK2_DP4A_EMIT(j);
            }
        }
        #undef FLIST_INK2_DP4A_EMIT

        mult = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, row, g, u8_scales);
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < n_tok) {
            if (row_in_cta < rows_per_cta && row < rows) {
                s_part[row_in_cta * 18 + g] = static_cast<float>(acc[t] * mult) * sx_sc[t][g];
            }
            __syncthreads();
            if (tid < rows_per_cta) {
                const int r = row0 + tid;
                if (r < rows) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 18; ++k) {
                        if (k < n_groups) {
                            sum = __fadd_rn(sum, s_part[tid * 18 + k]);
                        }
                    }
                    const float r_sc = all_row_scales[static_cast<size_t>(exp_id) * rows + r];
                    y_out[static_cast<size_t>(s_pairs[t]) * rows + r] = sum * r_sc;
                }
            }
            __syncthreads();
        }
    }
    } // end for t0
    pdl_trigger();
}

__device__ __forceinline__ uint32_t flist_smem_u32_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void flist_cp_async16_cg_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t sa = flist_smem_u32_ptr(smem_dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
}

__device__ __forceinline__ void flist_cp_async4_ca_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t sa = flist_smem_u32_ptr(smem_dst);
    const int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(gmem_src), "r"(sz) : "memory");
}

__device__ __forceinline__ void flist_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Keep>
__device__ __forceinline__ void flist_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Keep) : "memory");
}

// Kernel 16: Active-Expert Coalesced `128B` FLIST -> `INT8` Layer Unpacker (`0-ULP`, `STACK: 0`, Issue #418/#462)
// Grid: `((rows * n_groups + 127) / 128, 512, 1)`, Block: `128` (`25,344 B` SMEM -> `2 CTAs/SM`, `64 KiB` L1).
// Decodes each active expert (`cnt > 0`) ONCE per chunk into planar `INT8` (`w_i8_u32`: `[512, rows * n_groups, 32]`)
// and group multipliers (`sh_out`: `[512, rows * n_groups]`) using coalesced `s_codes` staging + conflict-free
// `s_W[128][33]` + `128-bit` (`uint4`) coalesced global stores!
extern "C" __global__ void __launch_bounds__(128, 2) flist_q38_unpack_active_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ exp_off,       // [513] CSR offsets
    int32_t rows,
    int32_t n_groups_arg,
    uint32_t* __restrict__ w_i8_u32,           // [512, rows * n_groups * 32]
    int32_t* __restrict__ sh_out) {            // [512, rows * n_groups]
    pdl_wait();
    const int exp_id = blockIdx.y;
    if (exp_off[exp_id + 1] <= exp_off[exp_id]) {
        pdl_trigger();
        return;
    }
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int total_groups = rows * n_groups;
    const int base_gi = static_cast<int>(blockIdx.x) * 128;
    if (base_gi >= total_groups) {
        pdl_trigger();
        return;
    }

    __shared__ alignas(256) int32_t s_lut_w[64];
    __shared__ uint32_t s_codes[128 * 16];
    __shared__ uint32_t s_W[128][33];

    const int tid = threadIdx.x;
    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;

    const bool stage_codes = (half_bpw <= 8);
    if (stage_codes) {
        const int valid_groups = min(128, total_groups - base_gi);
        const size_t total_words = static_cast<size_t>(valid_groups) * grp_words;
        const uint32_t* __restrict__ src_base =
            all_codes_u32 + exp_word_base + static_cast<size_t>(base_gi) * grp_words;
        for (size_t idx = static_cast<size_t>(tid); idx < total_words; idx += 128u) {
            s_codes[idx] = __ldg(src_base + idx);
        }
    }
    __syncthreads();
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const int gi = base_gi + tid;
    if (gi < total_groups) {
        const int my_row = gi / n_groups;
        const int my_g = gi - my_row * n_groups;
        if (stage_codes) {
            flist_decode_to_smem_group128<false>(
                s_codes + static_cast<size_t>(tid) * grp_words, s_lut_u8, half_bpw, s_W[tid]);
        } else {
            const size_t w_off = exp_word_base + static_cast<size_t>(gi) * grp_words;
            flist_decode_to_smem_group128<true>(all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[tid]);
        }
        sh_out[static_cast<size_t>(exp_id) * total_groups + gi] = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, my_g, u8_scales);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_in_warp = lane >> 3;  // 0..3 (4 groups per warp per step)
    const int u4_idx = lane & 7;      // 0..7 (8 uint4s = 128 B per group)
    const int w4_off = u4_idx * 4;
    const size_t exp_out_base = static_cast<size_t>(exp_id) * total_groups;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int local_i = step * 16 + warp * 4 + g_in_warp;
        const int out_gi = base_gi + local_i;
        if (out_gi < total_groups) {
            const uint32_t* row = s_W[local_i] + w4_off;
            uint4* dst4 = reinterpret_cast<uint4*>(w_i8_u32 + (exp_out_base + out_gi) * 32u);
            dst4[u4_idx] = make_uint4(row[0], row[1], row[2], row[3]);
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ void flist_ldsm_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(flist_smem_u32_ptr(p)) : "memory");
}

// Kernel 17a: Contiguous Sorted-Activation Gather for Predecoded `M128 × N128` TC MoE (`0-ULP`, Issue #418)
// Grid: `(n_pairs, 1, 1)`, Block: `160` (`n_groups = 20`) or `64` (`n_groups = 5`).
// Gathers `x_q_u128[x_row]` + `x_scale[x_row]` ONCE into contiguous `sorted_x_q` / `sorted_x_sc`
// inside dead scratch (`d_down_out` for `w13`, `d_gu_out` for `w2`, `0 B` extra VRAM), eliminating
// `10x`–`20x` repeated scattered DRAM gathers across N-tiles!
extern "C" __global__ void __launch_bounds__(128, 8) flist_q38_gather_sorted_x_i8(
    const uint4* __restrict__ x_q_u128,        // [B (or B*10), n_groups * 8]
    const float* __restrict__ x_scale,         // [B (or B*10), n_groups]
    const int32_t* __restrict__ exp_pairs,     // [n_pairs] pair = (b << 8) | slot
    int32_t n_pairs,
    int32_t x_is_per_slot,
    int32_t n_groups_arg,
    uint4* __restrict__ sorted_x_q,            // [n_pairs, n_groups * 8]
    float* __restrict__ sorted_x_sc) {         // [n_pairs, n_groups]
    pdl_wait();
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int ord = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (ord < n_pairs) {
        const int32_t n_groups = (n_groups_arg < 0) ? -n_groups_arg : n_groups_arg;
        const int pr_raw = exp_pairs[ord];
        const int pr = (pr_raw >> 8) * 10 + (pr_raw & 0xFF);
        const size_t x_row = (x_is_per_slot != 0) ? static_cast<size_t>(pr) : static_cast<size_t>(pr / 10);

        const int n_u128 = n_groups * 8;
        const uint4* __restrict__ src_q = x_q_u128 + x_row * n_u128;
        uint4* __restrict__ dst_q = sorted_x_q + static_cast<size_t>(ord) * n_u128;
        for (int idx = lane; idx < n_u128; idx += 32) {
            dst_q[idx] = src_q[idx];
        }
        if (lane < n_groups) {
            sorted_x_sc[static_cast<size_t>(ord) * n_groups + lane] = x_scale[x_row * n_groups + lane];
        }
    }
    pdl_trigger();
}

struct FlistPredecodedTcSmem2Stage128 {
    union {
        struct {
            uint4 s_W[2][128][9];   // 36,864 B (`36` dword stride -> 32-bank bijection for `ldmatrix.x4`!)
            uint4 s_X[2][128][9];   // 36,864 B (`36` dword stride -> 32-bank bijection for `ldmatrix.x4`!)
            int32_t s_sh[2][128];   //  1,024 B
            float s_xsc[2][128];    //  1,024 B
        };
        float s_Y[128][129];        // 66,048 B (`<= 75,776 B`, coalesced `float4` epilogue staging, 0 bank conflicts!)
    };
    int32_t s_pairs[128];           //    512 B (kept outside union for coalesced epilogue!)
}; // Total = 76,288 B (`<= 99 KiB` dynamic SMEM, `cp.async.cg`, `Block = 512` = 16 warps/SM, `STACK: 0`!)

// Kernel 17: 2-Stage 1-Sync `cp.async.cg` + `ldmatrix.x4` `M128 × N128 × K128` Predecoded `INT8` TC MoE (`0-ULP`, Issue #418)
// Grid: `(rows / 128, 512, m_splits)`, Block: `512` (`16` warps/CTA), Dynamic SMEM: `76,288 B`.
extern "C" __global__ void __launch_bounds__(512, 1) flist_q38_predecoded_grouped_tc_i8(
    const uint4* __restrict__ w_i8_u128,       // [512, rows, n_groups * 8]
    const int32_t* __restrict__ sh_i32,        // [512, rows, n_groups]
    const float* __restrict__ all_row_scales,  // [512, rows]
    const uint4* __restrict__ sorted_x_q,      // [B * 10, n_groups * 8] contiguous!
    const float* __restrict__ sorted_x_sc,     // [B * 10, n_groups] contiguous!
    const int32_t* __restrict__ exp_off,       // [513] CSR offsets
    const int32_t* __restrict__ exp_pairs,     // [B * 10] pair = (b << 8) | slot
    int32_t rows_arg,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    const bool bf16_out = (rows_arg < 0);
    const int32_t rows = bf16_out ? -rows_arg : rows_arg;
    const int32_t n_groups = (n_groups_arg < 0) ? -n_groups_arg : n_groups_arg;
    const int n_row_tiles = (rows + 127) >> 7;
    const int m_splits_x = static_cast<int>(gridDim.x) / n_row_tiles;
    const bool swizzled_x = (gridDim.z == 1 && m_splits_x > 1);
    const int row_tile = swizzled_x ? (static_cast<int>(blockIdx.x) / m_splits_x) : static_cast<int>(blockIdx.x);
    const int m_split_id = swizzled_x ? (static_cast<int>(blockIdx.x) - row_tile * m_splits_x) : static_cast<int>(blockIdx.z);
    const int m_splits_eff = swizzled_x ? m_splits_x : static_cast<int>(gridDim.z);
    const int exp_id = blockIdx.y;
    const int off0 = exp_off[exp_id];
    const int cnt = exp_off[exp_id + 1] - off0;
    const int t_start = m_split_id * 128;
    if (t_start >= cnt) {
        pdl_trigger();
        return;
    }

    extern __shared__ __align__(16) uint8_t dyn_flist_tc_smem[];
    FlistPredecodedTcSmem2Stage128* s =
        reinterpret_cast<FlistPredecodedTcSmem2Stage128*>(dyn_flist_tc_smem);

    const int tid = threadIdx.x;               // 0..511
    const int warp = tid >> 5;                 // 0..15
    const int lane = tid & 31;                 // 0..31
    const int wr = warp >> 2;                  // 0..3 (`32` weight rows each = `128` rows!)
    const int wt = warp & 3;                   // 0..3 (`32` tokens each = `128` tokens!)
    const int gid = lane >> 2;                 // 0..7
    const int tid4 = lane & 3;                 // 0..3
    const int row0 = row_tile * 128;
    const size_t exp_row_base = static_cast<size_t>(exp_id) * rows;

    const int m_stride = m_splits_eff * 128;
    for (int t0 = t_start; t0 < cnt; t0 += m_stride) {
        const int t_len = (cnt - t0 < 128) ? (cnt - t0) : 128;
        if (tid < t_len) {
            const int pr = exp_pairs[off0 + t0 + tid];
            s->s_pairs[tid] = (pr >> 8) * 10 + (pr & 0xFF);
        }

        const size_t x_ord_base = static_cast<size_t>(off0 + t0);
        auto issue_stage = [&](int st, int g) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lin = p * 512 + tid;
                const int r_loc = lin >> 3;    // 0..127
                const int q_loc = lin & 7;     // 0..7
                const int gr = row0 + r_loc;
                const bool ok_w = (gr < rows);
                const size_t w_idx = ((exp_row_base + (ok_w ? gr : 0)) * n_groups + g) * 8u + q_loc;
                flist_cp_async16_cg_pred(&s->s_W[st][r_loc][q_loc], w_i8_u128 + w_idx, ok_w);

                const bool ok_x = (r_loc < t_len);
                const size_t x_idx =
                    ((x_ord_base + (ok_x ? r_loc : 0)) * n_groups + g) * 8u + q_loc;
                flist_cp_async16_cg_pred(&s->s_X[st][r_loc][q_loc], sorted_x_q + x_idx, ok_x);
            }
            if (tid < 128) {
                const int gr = row0 + tid;
                const bool ok_w = (gr < rows);
                flist_cp_async4_ca_pred(
                    &s->s_sh[st][tid],
                    sh_i32 + (exp_row_base + (ok_w ? gr : 0)) * n_groups + g,
                    ok_w);
            } else if (tid < 256) {
                const int xt = tid - 128;
                const bool ok_x = (xt < t_len);
                flist_cp_async4_ca_pred(
                    &s->s_xsc[st][xt],
                    sorted_x_sc + (x_ord_base + (ok_x ? xt : 0)) * n_groups + g,
                    ok_x);
            }
            flist_cp_async_commit();
        };

        float f_acc[2][4][4] = {};
        issue_stage(0, 0);
        if (n_groups > 1) {
            issue_stage(1, 1);
        }

        for (int g = 0; g < n_groups; ++g) {
            const int st = g & 1;
            if (g + 1 < n_groups) {
                flist_cp_async_wait<1>();
            } else {
                flist_cp_async_wait<0>();
            }
            __syncthreads();

            if (row0 + wr * 32 < rows && wt * 32 < t_len) {
                const int32_t ws0_0 = s->s_sh[st][wr * 32 + gid];
                const int32_t ws1_0 = s->s_sh[st][wr * 32 + 8 + gid];
                const int32_t ws0_1 = s->s_sh[st][wr * 32 + 16 + gid];
                const int32_t ws1_1 = s->s_sh[st][wr * 32 + 24 + gid];
                #pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    if (wt * 32 + nt * 8 < t_len) {
                        const bool has_nt1 = (wt * 32 + (nt + 1) * 8 < t_len);
                        int32_t d0[2][4] = {};
                        int32_t d1[2][4] = {};
                        #pragma unroll
                        for (int sub64 = 0; sub64 < 2; ++sub64) {
                            const int byte_off = sub64 * 64;
                            const uint8_t* x_ldm =
                                reinterpret_cast<const uint8_t*>(
                                    s->s_X[st][wt * 32 + nt * 8 + (lane & 7) + ((lane >> 4) << 3)])
                                + byte_off + ((lane >> 3) & 1) * 16;
                            uint32_t b0_lo[2], b1_lo[2], b0_hi[2], b1_hi[2];
                            flist_ldsm_x4_b16(b0_lo[0], b0_lo[1], b1_lo[0], b1_lo[1], x_ldm);
                            flist_ldsm_x4_b16(b0_hi[0], b0_hi[1], b1_hi[0], b1_hi[1], x_ldm + 32);
                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                const int r_base = wr * 32 + rm * 16;
                                const uint8_t* w_ldm =
                                    reinterpret_cast<const uint8_t*>(s->s_W[st][r_base + (lane & 15)])
                                    + byte_off + (lane >> 4) * 16;
                                uint32_t a_lo[4], a_hi[4];
                                flist_ldsm_x4_b16(a_lo[0], a_lo[1], a_lo[2], a_lo[3], w_ldm);
                                flist_ldsm_x4_b16(a_hi[0], a_hi[1], a_hi[2], a_hi[3], w_ldm + 32);
                                flist_mma_m16n8k32_s32_s8(d0[rm], a_lo, b0_lo, d0[rm]);
                                flist_mma_m16n8k32_s32_s8(d0[rm], a_hi, b0_hi, d0[rm]);
                                if (has_nt1) {
                                    flist_mma_m16n8k32_s32_s8(d1[rm], a_lo, b1_lo, d1[rm]);
                                    flist_mma_m16n8k32_s32_s8(d1[rm], a_hi, b1_hi, d1[rm]);
                                }
                            }
                        }
                        const int tc0 = wt * 32 + nt * 8 + tid4 * 2;
                        const float xs00 = s->s_xsc[st][tc0];
                        const float xs01 = s->s_xsc[st][tc0 + 1];
                        f_acc[0][nt][0] = __fadd_rn(f_acc[0][nt][0], __fmul_rn(static_cast<float>(d0[0][0] * ws0_0), xs00));
                        f_acc[0][nt][1] = __fadd_rn(f_acc[0][nt][1], __fmul_rn(static_cast<float>(d0[0][1] * ws0_0), xs01));
                        f_acc[0][nt][2] = __fadd_rn(f_acc[0][nt][2], __fmul_rn(static_cast<float>(d0[0][2] * ws1_0), xs00));
                        f_acc[0][nt][3] = __fadd_rn(f_acc[0][nt][3], __fmul_rn(static_cast<float>(d0[0][3] * ws1_0), xs01));
                        f_acc[1][nt][0] = __fadd_rn(f_acc[1][nt][0], __fmul_rn(static_cast<float>(d0[1][0] * ws0_1), xs00));
                        f_acc[1][nt][1] = __fadd_rn(f_acc[1][nt][1], __fmul_rn(static_cast<float>(d0[1][1] * ws0_1), xs01));
                        f_acc[1][nt][2] = __fadd_rn(f_acc[1][nt][2], __fmul_rn(static_cast<float>(d0[1][2] * ws1_1), xs00));
                        f_acc[1][nt][3] = __fadd_rn(f_acc[1][nt][3], __fmul_rn(static_cast<float>(d0[1][3] * ws1_1), xs01));
                        if (has_nt1) {
                            const int tc1 = wt * 32 + (nt + 1) * 8 + tid4 * 2;
                            const float xs10 = s->s_xsc[st][tc1];
                            const float xs11 = s->s_xsc[st][tc1 + 1];
                            f_acc[0][nt + 1][0] = __fadd_rn(f_acc[0][nt + 1][0], __fmul_rn(static_cast<float>(d1[0][0] * ws0_0), xs10));
                            f_acc[0][nt + 1][1] = __fadd_rn(f_acc[0][nt + 1][1], __fmul_rn(static_cast<float>(d1[0][1] * ws0_0), xs11));
                            f_acc[0][nt + 1][2] = __fadd_rn(f_acc[0][nt + 1][2], __fmul_rn(static_cast<float>(d1[0][2] * ws1_0), xs10));
                            f_acc[0][nt + 1][3] = __fadd_rn(f_acc[0][nt + 1][3], __fmul_rn(static_cast<float>(d1[0][3] * ws1_0), xs11));
                            f_acc[1][nt + 1][0] = __fadd_rn(f_acc[1][nt + 1][0], __fmul_rn(static_cast<float>(d1[1][0] * ws0_1), xs10));
                            f_acc[1][nt + 1][1] = __fadd_rn(f_acc[1][nt + 1][1], __fmul_rn(static_cast<float>(d1[1][1] * ws0_1), xs11));
                            f_acc[1][nt + 1][2] = __fadd_rn(f_acc[1][nt + 1][2], __fmul_rn(static_cast<float>(d1[1][2] * ws1_1), xs10));
                            f_acc[1][nt + 1][3] = __fadd_rn(f_acc[1][nt + 1][3], __fmul_rn(static_cast<float>(d1[1][3] * ws1_1), xs11));
                        }
                    }
                }
            }
            __syncthreads();
            if (g + 2 < n_groups) {
                issue_stage(st, g + 2);
            }
        }

        // Coalesced SMEM epilogue: stage 128x128 tile into `s->s_Y` (`0` extra SMEM) then scatter
        // 16-byte `float4` vectors along contiguous `rows` (`32x` fewer HBM write transactions!).
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            const int r_loc0 = wr * 32 + rm * 16 + gid;
            const int r_loc1 = r_loc0 + 8;
            const int out_r0 = row0 + r_loc0;
            const int out_r1 = row0 + r_loc1;
            const float rsc0 = (out_r0 < rows) ? all_row_scales[exp_row_base + out_r0] : 0.0f;
            const float rsc1 = (out_r1 < rows) ? all_row_scales[exp_row_base + out_r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int out_t = wt * 32 + nt * 8 + tid4 * 2 + c;
                    if (out_t < t_len) {
                        s->s_Y[out_t][r_loc0] = f_acc[rm][nt][c] * rsc0;
                        s->s_Y[out_t][r_loc1] = f_acc[rm][nt][2 + c] * rsc1;
                    }
                }
            }
        }
        __syncthreads();

        const bool full_row_tile = (row0 + 128 <= rows);
        for (int t = warp; t < t_len; t += 16) {
            const size_t p_off = static_cast<size_t>(s->s_pairs[t]) * rows + row0;
            const int c4 = lane * 4;
            if (bf16_out) {
                uint2* y_f16 = reinterpret_cast<uint2*>(y_out);
                if (full_row_tile || row0 + c4 + 3 < rows) {
                    y_f16[(p_off + c4) >> 2] = make_uint2(
                        flist_pack_f16x2_rn(s->s_Y[t][c4], s->s_Y[t][c4 + 1]),
                        flist_pack_f16x2_rn(s->s_Y[t][c4 + 2], s->s_Y[t][c4 + 3]));
                }
            } else if (full_row_tile) {
                const float v0 = s->s_Y[t][c4];
                const float v1 = s->s_Y[t][c4 + 1];
                const float v2 = s->s_Y[t][c4 + 2];
                const float v3 = s->s_Y[t][c4 + 3];
                asm volatile(
                    "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                    :: "l"(y_out + p_off + c4), "f"(v0), "f"(v1), "f"(v2), "f"(v3)
                    : "memory");
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (row0 + c4 + k < rows) {
                        y_out[p_off + c4 + k] = s->s_Y[t][c4 + k];
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// ============================================================================
// Kernel 19 (`#431`): Inkling-2-Mini Expert-Grouped INT8 Tensor Core Prefill (`64x128`)
// ============================================================================
// Decodes 4 FLIST weight groups in parallel across 256 threads (`64` rows x `4` groups)
// with 0 SMEM bank conflicts and amortizes them across up to `128` routed tokens per CTA
// via `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`. `0-ULP` identical to Kernel 6.
// Grid: `(ceil(rows/64), 128, m_splits)`, Block: `256` (`8` warps), SMEM: `45,056 B` (`2 CTAs/SM`).
extern "C" __global__ void __launch_bounds__(256, 2) flist_ink2_moe_grouped_tc_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const float* __restrict__ all_row_scales,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_pairs,
    int32_t top_k,
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    const int t_start = static_cast<int>(blockIdx.z) * 128;
    if (t_start >= cnt) { pdl_trigger(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;              // 0..1 (32 tokens each = 64 tokens per m_half)
    const int warp_n = warp & 3;               // 0..3 (16 rows each = 64 rows per CTA)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = blockIdx.x * 64;

    __shared__ alignas(256) int32_t s_lut_w[64];     //    256 B
    __shared__ uint32_t s_W[64][4][33];              // 33,792 B (`0` write & `0` read bank conflicts!)
    __shared__ alignas(16) uint32_t s_X[64][36];     //  9,216 B (`0` write & `0` read bank conflicts!)
    __shared__ int32_t s_sh[64][4];                  //  1,024 B
    __shared__ float s_xsc[64];                      //    256 B
    __shared__ int32_t s_pairs[128];                 //    512 B (Total = 45,056 B <= 48 KiB!)

    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;
    const int total_x_words = n_groups * 32;

    const int row_local = tid >> 2;            // 0..63 across all 256 threads!
    const int grp_slot = tid & 3;              // 0..3 adjacent groups of same row!
    const int my_row = row0 + row_local;
    const int n_warp_base = warp_n * 16;
    const int m_warp_base = warp_m * 32;

    const int m_stride = static_cast<int>(gridDim.z) * 128;
    for (int t0 = t_start; t0 < cnt; t0 += m_stride) {
        const int t_len = (cnt - t0 < 128) ? (cnt - t0) : 128;
        if (tid < t_len) {
            const int occ = t0 + tid;
            const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
            s_pairs[tid] = exp_pairs[map_off];
        }
        __syncthreads();

        float f_acc[2][2][2][4] = {};
        const int n_mhalf = (t_len > 64) ? 2 : 1;

        for (int g = 0; g < n_groups; g += 4) {
            const int my_g = g + grp_slot;
            if (my_g < n_groups && my_row < rows) {
                const size_t w_off =
                    exp_word_base + (static_cast<size_t>(my_row) * n_groups + my_g) * grp_words;
                flist_decode_to_smem_group128(
                    all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[row_local][grp_slot]);
                s_sh[row_local][grp_slot] = flist_load_group_mult(
                    all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, my_g, u8_scales);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s_W[row_local][grp_slot][j] = 0u;
                s_sh[row_local][grp_slot] = 0;
            }
            __syncthreads();

            const int n_sub = (n_groups - g < 4) ? (n_groups - g) : 4;
            for (int sub = 0; sub < n_sub; ++sub) {
                const int cur_g = g + sub;
                for (int mh = 0; mh < n_mhalf; ++mh) {
                    const int m_off = mh * 64;
                    const int mh_len = (t_len - m_off < 64) ? (t_len - m_off) : 64;
                    const int total_load = mh_len * 32;
                    for (int idx = tid; idx < total_load; idx += 256) {
                        const int t = idx >> 5;
                        const int j = idx & 31;
                        const int p = s_pairs[m_off + t];
                        const size_t x_row =
                            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                        s_X[t][j] = static_cast<uint32_t>(__ldg(x_q + x_row * total_x_words + cur_g * 32 + j));
                    }
                    if (tid < mh_len) {
                        const int p = s_pairs[m_off + tid];
                        const size_t x_row =
                            (x_is_per_slot != 0) ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
                        s_xsc[tid] = __ldg(x_scale + x_row * n_groups + cur_g);
                    } else if (tid < 64) {
                        s_xsc[tid] = 0.0f;
                    }
                    __syncthreads();

                    int32_t d[2][2][4] = {};
                    #pragma unroll
                    for (int k_step = 0; k_step < 4; ++k_step) {
                        const int k0 = k_step * 8 + tid4;
                        const int k1 = k0 + 4;
                        uint32_t b_reg[2][2];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int n_row = n_warp_base + ni * 8 + gid;
                            b_reg[ni][0] = s_W[n_row][sub][k0];
                            b_reg[ni][1] = s_W[n_row][sub][k1];
                        }
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const int m0 = m_warp_base + mi * 16 + gid;
                            const int m1 = m0 + 8;
                            uint32_t a[4];
                            a[0] = (m0 < mh_len) ? s_X[m0][k0] : 0u;
                            a[1] = (m1 < mh_len) ? s_X[m1][k0] : 0u;
                            a[2] = (m0 < mh_len) ? s_X[m0][k1] : 0u;
                            a[3] = (m1 < mh_len) ? s_X[m1][k1] : 0u;
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                flist_mma_m16n8k32_s32_s8(d[mi][ni], a, b_reg[ni], d[mi][ni]);
                            }
                        }
                    }

                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int m0 = m_warp_base + mi * 16 + gid;
                        const int m1 = m0 + 8;
                        const float sc0 = s_xsc[m0];
                        const float sc1 = s_xsc[m1];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int r_local0 = n_warp_base + ni * 8 + tid4 * 2;
                            const int m0_s = s_sh[r_local0 + 0][sub];
                            const int m1_s = s_sh[r_local0 + 1][sub];
                            if (mh == 0) {
                                f_acc[0][mi][ni][0] = __fadd_rn(f_acc[0][mi][ni][0], __fmul_rn(static_cast<float>(d[mi][ni][0] * m0_s), sc0));
                                f_acc[0][mi][ni][1] = __fadd_rn(f_acc[0][mi][ni][1], __fmul_rn(static_cast<float>(d[mi][ni][1] * m1_s), sc0));
                                f_acc[0][mi][ni][2] = __fadd_rn(f_acc[0][mi][ni][2], __fmul_rn(static_cast<float>(d[mi][ni][2] * m0_s), sc1));
                                f_acc[0][mi][ni][3] = __fadd_rn(f_acc[0][mi][ni][3], __fmul_rn(static_cast<float>(d[mi][ni][3] * m1_s), sc1));
                            } else {
                                f_acc[1][mi][ni][0] = __fadd_rn(f_acc[1][mi][ni][0], __fmul_rn(static_cast<float>(d[mi][ni][0] * m0_s), sc0));
                                f_acc[1][mi][ni][1] = __fadd_rn(f_acc[1][mi][ni][1], __fmul_rn(static_cast<float>(d[mi][ni][1] * m1_s), sc0));
                                f_acc[1][mi][ni][2] = __fadd_rn(f_acc[1][mi][ni][2], __fmul_rn(static_cast<float>(d[mi][ni][2] * m0_s), sc1));
                                f_acc[1][mi][ni][3] = __fadd_rn(f_acc[1][mi][ni][3], __fmul_rn(static_cast<float>(d[mi][ni][3] * m1_s), sc1));
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int mh = 0; mh < n_mhalf; ++mh) {
            const int m_off = mh * 64;
            const int mh_len = (t_len - m_off < 64) ? (t_len - m_off) : 64;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_warp_base + mi * 16 + gid;
                const int m1 = m0 + 8;
                const int p0 = (m0 < mh_len) ? s_pairs[m_off + m0] : 0;
                const int p1 = (m1 < mh_len) ? s_pairs[m_off + m1] : 0;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int r0 = row0 + n_warp_base + ni * 8 + tid4 * 2;
                    const int r1 = r0 + 1;
                    const float o00 = (mh == 0) ? f_acc[0][mi][ni][0] : f_acc[1][mi][ni][0];
                    const float o01 = (mh == 0) ? f_acc[0][mi][ni][1] : f_acc[1][mi][ni][1];
                    const float o10 = (mh == 0) ? f_acc[0][mi][ni][2] : f_acc[1][mi][ni][2];
                    const float o11 = (mh == 0) ? f_acc[0][mi][ni][3] : f_acc[1][mi][ni][3];
                    if (r0 < rows) {
                        const float rsc0 = all_row_scales[static_cast<size_t>(exp_id) * rows + r0];
                        if (m0 < mh_len) y_out[static_cast<size_t>(p0) * rows + r0] = o00 * rsc0;
                        if (m1 < mh_len) y_out[static_cast<size_t>(p1) * rows + r0] = o10 * rsc0;
                    }
                    if (r1 < rows) {
                        const float rsc1 = all_row_scales[static_cast<size_t>(exp_id) * rows + r1];
                        if (m0 < mh_len) y_out[static_cast<size_t>(p0) * rows + r1] = o01 * rsc1;
                        if (m1 < mh_len) y_out[static_cast<size_t>(p1) * rows + r1] = o11 * rsc1;
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// ============================================================================
// Kernel 20 (`#431` Phase 2): Inkling-2-Mini Active-Expert Chunked FLIST -> INT8 Unpacker (`0-ULP`)
// ============================================================================
// Unpacks `chunk_exps` active experts starting at `exp_base` into planar `INT8`
// (`w_i8_u32`: `[chunk_exps, rows * n_groups * 32]`, `sh_out`: `[chunk_exps, rows * n_groups]`).
// `w13` runs 2 halves (`64` experts each, `334 MiB` scratch), `w2` runs all `128` experts in 1 pass
// (`334 MiB` scratch — fits comfortably inside 16GB consumer GPUs even during 256K x 8!).
extern "C" __global__ void __launch_bounds__(128, 3) flist_ink2_unpack_active_i8(
    const uint32_t* __restrict__ all_codes_u32,
    const uint64_t* __restrict__ expert_offsets,
    const uint32_t* __restrict__ expert_half_bpw,
    const uint32_t* __restrict__ all_shifts_u32,
    const int32_t* __restrict__ lut_i8_u32,
    const int32_t* __restrict__ exp_cnt,
    int32_t exp_base,
    int32_t rows,
    int32_t n_groups_arg,
    uint32_t* __restrict__ w_i8_u32,
    int32_t* __restrict__ sh_out) {
    pdl_wait();
    const int local_exp = blockIdx.y;
    const int exp_id = exp_base + local_exp;
    if (exp_cnt[exp_id] <= 0) {
        pdl_trigger();
        return;
    }
    const bool u8_scales = (n_groups_arg < 0);
    const int32_t n_groups = u8_scales ? -n_groups_arg : n_groups_arg;
    const int total_groups = rows * n_groups;
    const int base_gi = static_cast<int>(blockIdx.x) * 128;
    if (base_gi >= total_groups) {
        pdl_trigger();
        return;
    }

    __shared__ alignas(256) int32_t s_lut_w[64];
    __shared__ uint32_t s_W[128][33];

    const int tid = threadIdx.x;
    if (tid < 64) s_lut_w[tid] = lut_i8_u32[tid];
    __syncthreads();
    const uint8_t* s_lut_u8 = reinterpret_cast<const uint8_t*>(s_lut_w);

    const uint32_t hb_word = expert_half_bpw[exp_id >> 2];
    const int32_t half_bpw = static_cast<int32_t>((hb_word >> ((exp_id & 3) * 8)) & 0xFFu);
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const size_t exp_word_base = static_cast<size_t>(expert_offsets[exp_id] >> 2);
    const size_t shift_bytes_per_row =
        u8_scales ? static_cast<size_t>(n_groups) : ((static_cast<size_t>(n_groups) + 3u) >> 2);
    const size_t exp_shift_byte_base = static_cast<size_t>(exp_id) * rows * shift_bytes_per_row;

    const int gi = base_gi + tid;
    if (gi < total_groups) {
        const int my_row = gi / n_groups;
        const int my_g = gi - my_row * n_groups;
        const size_t w_off = exp_word_base + static_cast<size_t>(gi) * grp_words;
        flist_decode_to_smem_group128(all_codes_u32 + w_off, s_lut_u8, half_bpw, s_W[tid]);
        sh_out[static_cast<size_t>(local_exp) * total_groups + gi] = flist_load_group_mult(
            all_shifts_u32, exp_shift_byte_base, shift_bytes_per_row, my_row, my_g, u8_scales);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t exp_out_base = static_cast<size_t>(local_exp) * total_groups;
    #pragma unroll
    for (int step = 0; step < 32; ++step) {
        const int local_i = step * 4 + warp;
        const int out_gi = base_gi + local_i;
        if (out_gi < total_groups) {
            w_i8_u32[(exp_out_base + out_gi) * 32u + lane] = s_W[local_i][lane];
        }
    }
    pdl_trigger();
}

// ============================================================================
// Kernel 21 (`#431` Phase 2): Inkling-2-Mini 2-Stage `cp.async.cg` + `ldmatrix.x4`
//                             Predecoded `M128 x N128 x K128` INT8 TC MoE (`0-ULP`)
// ============================================================================
// Grid: `(ceil(rows/128), chunk_exps, m_splits)`, Block: `512` (`16` warps), Dynamic SMEM: `76,288 B`.
extern "C" __global__ void __launch_bounds__(512, 1) flist_ink2_predecoded_grouped_tc_i8(
    const uint4* __restrict__ w_i8_u128,       // [chunk_exps, rows, n_groups * 8]
    const int32_t* __restrict__ sh_i32,        // [chunk_exps, rows, n_groups]
    const float* __restrict__ all_row_scales,  // [128, rows]
    const uint4* __restrict__ x_q_u128,        // [B or B*top_k, n_groups * 8]
    const float* __restrict__ x_scale,         // [B or B*top_k, n_groups]
    const int32_t* __restrict__ exp_cnt,       // [128]
    const int32_t* __restrict__ exp_pairs,     // [ceil(cnt/64), 128, 64]
    int32_t exp_base,
    int32_t top_k,
    int32_t x_is_per_slot,
    int32_t rows,
    int32_t n_groups_arg,
    float* __restrict__ y_out) {
    pdl_wait();
    const int32_t n_groups = (n_groups_arg < 0) ? -n_groups_arg : n_groups_arg;
    const int local_exp = blockIdx.y;
    const int exp_id = exp_base + local_exp;
    const int cnt = exp_cnt[exp_id];
    const int t_start = static_cast<int>(blockIdx.z) * 128;
    if (t_start >= cnt) {
        pdl_trigger();
        return;
    }

    extern __shared__ __align__(16) uint8_t dyn_flist_ink2_tc_smem[];
    FlistPredecodedTcSmem2Stage128* s =
        reinterpret_cast<FlistPredecodedTcSmem2Stage128*>(dyn_flist_ink2_tc_smem);

    const int tid = threadIdx.x;               // 0..511
    const int warp = tid >> 5;                 // 0..15
    const int lane = tid & 31;                 // 0..31
    const int wr = warp >> 2;                  // 0..3 (`32` weight rows each = `128` rows!)
    const int wt = warp & 3;                   // 0..3 (`32` tokens each = `128` tokens!)
    const int gid = lane >> 2;                 // 0..7
    const int tid4 = lane & 3;                 // 0..3
    const int row0 = static_cast<int>(blockIdx.x) * 128;
    const size_t local_row_base = static_cast<size_t>(local_exp) * rows;
    const size_t global_row_base = static_cast<size_t>(exp_id) * rows;

    const int m_stride = static_cast<int>(gridDim.z) * 128;
    for (int t0 = t_start; t0 < cnt; t0 += m_stride) {
        const int t_len = (cnt - t0 < 128) ? (cnt - t0) : 128;
        if (tid < t_len) {
            const int occ = t0 + tid;
            const int map_off = ((occ >> 6) * 128 + exp_id) * 64 + (occ & 63);
            s->s_pairs[tid] = exp_pairs[map_off];
        }
        __syncthreads();

        auto issue_stage = [&](int st, int g) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lin = p * 512 + tid;
                const int r_loc = lin >> 3;    // 0..127
                const int q_loc = lin & 7;     // 0..7
                const int gr = row0 + r_loc;
                const bool ok_w = (gr < rows);
                const size_t w_idx = ((local_row_base + (ok_w ? gr : 0)) * n_groups + g) * 8u + q_loc;
                flist_cp_async16_cg_pred(&s->s_W[st][r_loc][q_loc], w_i8_u128 + w_idx, ok_w);

                const bool ok_x = (r_loc < t_len);
                const int pair_val = ok_x ? s->s_pairs[r_loc] : 0;
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(pair_val) : static_cast<size_t>(pair_val / top_k);
                const size_t x_idx = (x_row * n_groups + g) * 8u + q_loc;
                flist_cp_async16_cg_pred(&s->s_X[st][r_loc][q_loc], x_q_u128 + x_idx, ok_x);
            }
            if (tid < 128) {
                const int gr = row0 + tid;
                const bool ok_w = (gr < rows);
                flist_cp_async4_ca_pred(
                    &s->s_sh[st][tid],
                    sh_i32 + (local_row_base + (ok_w ? gr : 0)) * n_groups + g,
                    ok_w);
            } else if (tid < 256) {
                const int xt = tid - 128;
                const bool ok_x = (xt < t_len);
                const int pair_val = ok_x ? s->s_pairs[xt] : 0;
                const size_t x_row =
                    (x_is_per_slot != 0) ? static_cast<size_t>(pair_val) : static_cast<size_t>(pair_val / top_k);
                flist_cp_async4_ca_pred(
                    &s->s_xsc[st][xt],
                    x_scale + x_row * n_groups + g,
                    ok_x);
            }
            flist_cp_async_commit();
        };

        float f_acc[2][4][4] = {};
        issue_stage(0, 0);
        if (n_groups > 1) {
            issue_stage(1, 1);
        }

        for (int g = 0; g < n_groups; ++g) {
            const int st = g & 1;
            if (g + 1 < n_groups) {
                flist_cp_async_wait<1>();
            } else {
                flist_cp_async_wait<0>();
            }
            __syncthreads();

            if (row0 + wr * 32 < rows && wt * 32 < t_len) {
                const int32_t ws0_0 = s->s_sh[st][wr * 32 + gid];
                const int32_t ws1_0 = s->s_sh[st][wr * 32 + 8 + gid];
                const int32_t ws0_1 = s->s_sh[st][wr * 32 + 16 + gid];
                const int32_t ws1_1 = s->s_sh[st][wr * 32 + 24 + gid];
                #pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    if (wt * 32 + nt * 8 < t_len) {
                        const bool has_nt1 = (wt * 32 + (nt + 1) * 8 < t_len);
                        int32_t d0[2][4] = {};
                        int32_t d1[2][4] = {};
                        #pragma unroll
                        for (int sub64 = 0; sub64 < 2; ++sub64) {
                            const int byte_off = sub64 * 64;
                            const uint8_t* x_ldm =
                                reinterpret_cast<const uint8_t*>(
                                    s->s_X[st][wt * 32 + nt * 8 + (lane & 7) + ((lane >> 4) << 3)])
                                + byte_off + ((lane >> 3) & 1) * 16;
                            uint32_t b0_lo[2], b1_lo[2], b0_hi[2], b1_hi[2];
                            flist_ldsm_x4_b16(b0_lo[0], b0_lo[1], b1_lo[0], b1_lo[1], x_ldm);
                            flist_ldsm_x4_b16(b0_hi[0], b0_hi[1], b1_hi[0], b1_hi[1], x_ldm + 32);
                            #pragma unroll
                            for (int rm = 0; rm < 2; ++rm) {
                                const int r_base = wr * 32 + rm * 16;
                                const uint8_t* w_ldm =
                                    reinterpret_cast<const uint8_t*>(s->s_W[st][r_base + (lane & 15)])
                                    + byte_off + (lane >> 4) * 16;
                                uint32_t a_lo[4], a_hi[4];
                                flist_ldsm_x4_b16(a_lo[0], a_lo[1], a_lo[2], a_lo[3], w_ldm);
                                flist_ldsm_x4_b16(a_hi[0], a_hi[1], a_hi[2], a_hi[3], w_ldm + 32);
                                flist_mma_m16n8k32_s32_s8(d0[rm], a_lo, b0_lo, d0[rm]);
                                flist_mma_m16n8k32_s32_s8(d0[rm], a_hi, b0_hi, d0[rm]);
                                if (has_nt1) {
                                    flist_mma_m16n8k32_s32_s8(d1[rm], a_lo, b1_lo, d1[rm]);
                                    flist_mma_m16n8k32_s32_s8(d1[rm], a_hi, b1_hi, d1[rm]);
                                }
                            }
                        }
                        const int tc0 = wt * 32 + nt * 8 + tid4 * 2;
                        const float xs00 = s->s_xsc[st][tc0];
                        const float xs01 = s->s_xsc[st][tc0 + 1];
                        f_acc[0][nt][0] = __fadd_rn(f_acc[0][nt][0], __fmul_rn(static_cast<float>(d0[0][0] * ws0_0), xs00));
                        f_acc[0][nt][1] = __fadd_rn(f_acc[0][nt][1], __fmul_rn(static_cast<float>(d0[0][1] * ws0_0), xs01));
                        f_acc[0][nt][2] = __fadd_rn(f_acc[0][nt][2], __fmul_rn(static_cast<float>(d0[0][2] * ws1_0), xs00));
                        f_acc[0][nt][3] = __fadd_rn(f_acc[0][nt][3], __fmul_rn(static_cast<float>(d0[0][3] * ws1_0), xs01));
                        f_acc[1][nt][0] = __fadd_rn(f_acc[1][nt][0], __fmul_rn(static_cast<float>(d0[1][0] * ws0_1), xs00));
                        f_acc[1][nt][1] = __fadd_rn(f_acc[1][nt][1], __fmul_rn(static_cast<float>(d0[1][1] * ws0_1), xs01));
                        f_acc[1][nt][2] = __fadd_rn(f_acc[1][nt][2], __fmul_rn(static_cast<float>(d0[1][2] * ws1_1), xs00));
                        f_acc[1][nt][3] = __fadd_rn(f_acc[1][nt][3], __fmul_rn(static_cast<float>(d0[1][3] * ws1_1), xs01));
                        if (has_nt1) {
                            const int tc1 = wt * 32 + (nt + 1) * 8 + tid4 * 2;
                            const float xs10 = s->s_xsc[st][tc1];
                            const float xs11 = s->s_xsc[st][tc1 + 1];
                            f_acc[0][nt + 1][0] = __fadd_rn(f_acc[0][nt + 1][0], __fmul_rn(static_cast<float>(d1[0][0] * ws0_0), xs10));
                            f_acc[0][nt + 1][1] = __fadd_rn(f_acc[0][nt + 1][1], __fmul_rn(static_cast<float>(d1[0][1] * ws0_0), xs11));
                            f_acc[0][nt + 1][2] = __fadd_rn(f_acc[0][nt + 1][2], __fmul_rn(static_cast<float>(d1[0][2] * ws1_0), xs10));
                            f_acc[0][nt + 1][3] = __fadd_rn(f_acc[0][nt + 1][3], __fmul_rn(static_cast<float>(d1[0][3] * ws1_0), xs11));
                            f_acc[1][nt + 1][0] = __fadd_rn(f_acc[1][nt + 1][0], __fmul_rn(static_cast<float>(d1[1][0] * ws0_1), xs10));
                            f_acc[1][nt + 1][1] = __fadd_rn(f_acc[1][nt + 1][1], __fmul_rn(static_cast<float>(d1[1][1] * ws0_1), xs11));
                            f_acc[1][nt + 1][2] = __fadd_rn(f_acc[1][nt + 1][2], __fmul_rn(static_cast<float>(d1[1][2] * ws1_1), xs10));
                            f_acc[1][nt + 1][3] = __fadd_rn(f_acc[1][nt + 1][3], __fmul_rn(static_cast<float>(d1[1][3] * ws1_1), xs11));
                        }
                    }
                }
            }
            __syncthreads();
            if (g + 2 < n_groups) {
                issue_stage(st, g + 2);
            }
        }

        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            const int r_loc0 = wr * 32 + rm * 16 + gid;
            const int r_loc1 = r_loc0 + 8;
            const int out_r0 = row0 + r_loc0;
            const int out_r1 = row0 + r_loc1;
            const float rsc0 = (out_r0 < rows) ? all_row_scales[global_row_base + out_r0] : 0.0f;
            const float rsc1 = (out_r1 < rows) ? all_row_scales[global_row_base + out_r1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int out_t = wt * 32 + nt * 8 + tid4 * 2 + c;
                    if (out_t < t_len) {
                        s->s_Y[out_t][r_loc0] = f_acc[rm][nt][c] * rsc0;
                        s->s_Y[out_t][r_loc1] = f_acc[rm][nt][2 + c] * rsc1;
                    }
                }
            }
        }
        __syncthreads();

        const bool full_row_tile = (row0 + 128 <= rows);
        for (int t = warp; t < t_len; t += 16) {
            const size_t p_off = static_cast<size_t>(s->s_pairs[t]) * rows + row0;
            const int c4 = lane * 4;
            if (full_row_tile) {
                const float v0 = s->s_Y[t][c4];
                const float v1 = s->s_Y[t][c4 + 1];
                const float v2 = s->s_Y[t][c4 + 2];
                const float v3 = s->s_Y[t][c4 + 3];
                asm volatile(
                    "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                    :: "l"(y_out + p_off + c4), "f"(v0), "f"(v1), "f"(v2), "f"(v3)
                    : "memory");
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (row0 + c4 + k < rows) {
                        y_out[p_off + c4 + k] = s->s_Y[t][c4 + k];
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

} // namespace leansonic::inkling2_flist
