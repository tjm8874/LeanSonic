// LeanSonic — Qwen/Qwen4-35B-A3B Native Blackwell (sm_120a / sm_121a) Kernel Suite (#482)
// ========================================================================================
// Architecture (40 layers, D=2048, HC=4, HC_D=8192, HC_LOW=256, 256 experts Top-8,
//               moe_inter=512, 30 GDN [16K/32V/128HD] + 10 FullAttn [16Q/2KV/256HD],
//               Layer-1 PLE/Engram [128 shards, D=2048], vocab=248,320):
//   - Native lossless BF16 dense projections (Backbone, Embed, LM Head, Shared Expert, PLE)
//   - Dual-mode MoE:
//       (a) Native BF16 (`gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]`)
//           for exact ground-truth BF16 reference logits & PPL on RTX PRO 5000 72GB
//       (b) Native FLIST v2 (`8.0 bpw` lossless FWHT-128 INT8 / `5.0 bpw` / `3.5 bpw`)
//           with 0-ULP identical execution across VRAM Resident and HostPinned Spilled tiers
//   - FP16 KV (20 KiB/tok) and INT8 KV (10 KiB/tok) up to 1M tokens on RTX PRO 5000 72GB

#ifndef __CUDACC_RTC__
#include "include/leansonic_verified.cuh"
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

namespace {

constexpr int kQ4D      = 2048;
constexpr int kQ4HcD    = 8192;
constexpr int kQ4TopK   = 8;
constexpr int kQ4MoeFf  = 512;
constexpr int kQ4Vocab  = 248320;
constexpr int kQ4QsaNQ  = 16;
constexpr int kQ4QsaNKV = 2;
constexpr int kQ4RopeD  = 64;
constexpr uint32_t kWeylMult = 0x61C88647u;

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __int_as_float(static_cast<int>(static_cast<uint32_t>(b) << 16));
}

// Exact IEEE FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa) -> f32 (handles normals & subnormals).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __int_as_float(static_cast<int>(sign));
        // Subnormal: (-1)^s * 2^(-6) * (man / 8) = (-1)^s * man * 2^(-9)
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t f_bits = sign | ((exp + 120u) << 23) | (man << 20);
    return __int_as_float(static_cast<int>(f_bits));
}

// Hardware Blackwell/Ada/Hopper (`sm_89+`) 4-byte E4M3FN -> 4 x FP32 (`0-ULP` bit-exact for all finite E4M3FN).
__device__ __forceinline__ void fp8x4_e4m3_to_f32x4(
    uint32_t w4, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01, h23;
    const uint16_t lo16 = static_cast<uint16_t>(w4 & 0xFFFFu);
    const uint16_t hi16 = static_cast<uint16_t>(w4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi16));
    f0 = f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
    f1 = f16_to_f32(static_cast<uint16_t>(h01 >> 16));
    f2 = f16_to_f32(static_cast<uint16_t>(h23 & 0xFFFFu));
    f3 = f16_to_f32(static_cast<uint16_t>(h23 >> 16));
#else
    f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(w4 & 0xFFu));
    f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 8) & 0xFFu));
    f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 16) & 0xFFu));
    f3 = fp8_e4m3_to_f32(static_cast<uint8_t>(w4 >> 24));
#endif
}

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float ptx_ln(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * 0.6931471805599453f;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_nr(float x) {
    return ptx_rcp(x);
}

__device__ __forceinline__ float ptx_rsqrt_nr(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ptx_sqrt(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ptx_sincos_reduced(float angle, float* s_out, float* c_out) {
    const float turns = floorf(angle * 0.15915494309189535f + 0.5f);
    const float r = fmaf(-turns, 6.283185307179586f, angle);
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

// 32-bit aligned byte extractor (eliminates scalar `LDG.E.[U/S]8` in SASS).
__device__ __forceinline__ uint8_t q4_ld_u8(const uint8_t* base, size_t idx) {
    const uint64_t addr = reinterpret_cast<uint64_t>(base) + static_cast<uint64_t>(idx);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(addr & ~uint64_t(3));
    return static_cast<uint8_t>((w >> ((addr & 3u) << 3)) & 0xFFu);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * ptx_rcp_nr(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return ptx_rcp_nr(1.0f + ptx_exp(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : ptx_ln(1.0f + ptx_exp(x));
}

__device__ __forceinline__ uint32_t q4_float_to_ord_u32(float f) {
    const float clean = (f == 0.0f) ? 0.0f : f;
    const uint32_t u = __float_as_uint(clean);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// 128-point normalized Fast Walsh-Hadamard Transform across 4 warps (or 1 warp × 4 elems/lane).
// Here one warp (32 lanes) transforms 128 floats held in 4 registers per lane (v0,v1,v2,v3).
__device__ __forceinline__ void fwht128_warp4(float& a0, float& a1, float& a2, float& a3, int lane) {
    // 2 intra-lane butterflies (strides 1, 2)
    float t0 = a0 + a1, t1 = a0 - a1;
    float t2 = a2 + a3, t3 = a2 - a3;
    a0 = t0 + t2; a2 = t0 - t2;
    a1 = t1 + t3; a3 = t1 - t3;
    // 5 inter-lane butterflies (strides 4, 8, 16, 32, 64 -> warp xor masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, a0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, a1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, a2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, a3, mask);
        a0 = hi ? (o0 - a0) : (a0 + o0);
        a1 = hi ? (o1 - a1) : (a1 + o1);
        a2 = hi ? (o2 - a2) : (a2 + o2);
        a3 = hi ? (o3 - a3) : (a3 + o3);
    }
    const float inv_s = 0.08838834764831845f; // 1 / sqrt(128)
    a0 *= inv_s; a1 *= inv_s; a2 *= inv_s; a3 *= inv_s;
}

// Generic + Fast-Unrolled (3.0 bpw `half_bpw=6`, 5.0 bpw `half_bpw=10`, 8.0 bpw `half_bpw=16`)
// FLIST 128-element group unpacker to 32 x packed `int8x4` (`uint32_t`).
// Bit-exact 0-ULP match with CPU `decode_flist_group128_i8`.
__device__ __forceinline__ void q4_flist_unpack_group128_u32(
    const uint32_t* __restrict__ grp_codes,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw,
    uint32_t* __restrict__ out_u32) {
    if (half_bpw == 6) {
        // 3.0 bpw (`k = 3`, 384 bits = 12 u32 = 3 streaming `uint4` loads, 100% compile-time shifts!)
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2];
#endif
        const uint32_t cw[12] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w
        };
        uint32_t state = 0u;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t w4 = 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                constexpr int k = 3;
                const int bit_pos = (j * 4 + sub) * 3;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                state = ((state << k) | (word & 7u)) & 0xFFFFu;
                const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                w4 |= (b << (sub * 8));
            }
            out_u32[j] = w4;
        }
        return;
    }
    if (half_bpw == 10) {
        // 5.0 bpw (`k = 5`, 640 bits = 20 u32 = 5 streaming `uint4` loads, 100% compile-time shifts!)
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2, v3, v4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(p4 + 3));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4.x),"=r"(v4.y),"=r"(v4.z),"=r"(v4.w) : "l"(p4 + 4));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2]; v3 = p4[3]; v4 = p4[4];
#endif
        const uint32_t cw[20] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            v4.x, v4.y, v4.z, v4.w
        };
        uint32_t state = 0u;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t w4 = 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                constexpr int k = 5;
                const int bit_pos = (j * 4 + sub) * 5;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                state = ((state << k) | (word & 31u)) & 0xFFFFu;
                const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                w4 |= (b << (sub * 8));
            }
            out_u32[j] = w4;
        }
        return;
    }
    if (half_bpw == 16) {
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = q4[c];
            out_u32[c * 4 + 0] = v.x;
            out_u32[c * 4 + 1] = v.y;
            out_u32[c * 4 + 2] = v.z;
            out_u32[c * 4 + 3] = v.w;
        }
        return;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd  = half_bpw - k_even;
    const uint32_t m_even = (1u << k_even) - 1u;
    const uint32_t m_odd  = (1u << k_odd) - 1u;
    uint32_t state = 0u;
    int bit_pos = 0;
    for (int j = 0; j < 32; ++j) {
        uint32_t w4 = 0u;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = ((sub & 1) == 0) ? k_even : k_odd;
            const uint32_t mask = ((sub & 1) == 0) ? m_even : m_odd;
            const int wi = bit_pos >> 5;
            const int bi = bit_pos & 31;
            uint32_t word = grp_codes[wi] >> bi;
            if (bi + k > 32) {
                word |= grp_codes[wi + 1] << (32 - bi);
            }
            const uint32_t sym = word & mask;
            state = ((state << k) | sym) & 0xFFFFu;
            const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
            w4 |= (b << (sub * 8));
            bit_pos += k;
        }
        out_u32[j] = w4;
    }
}

// 2-Thread Cooperative Half-Group Unpacker (`half` in `{0, 1}` -> `out_u32[half*16 .. half*16+15]`).
// Exploits the finite 16-bit trellis shift-register memory (`& 0xFFFFu`): `half == 1` (`sym 64..127`)
// seeds `state` from the preceding `<= 16` symbols (`6` symbols at 3.0 bpw, `4` symbols at 5.0 bpw)
// for 100% bit-exact (`0-ULP`) equivalence with `q4_flist_unpack_group128_u32` at 2x thread throughput!
__device__ __forceinline__ void q4_flist_unpack_group128_half_u32(
    const uint32_t* __restrict__ grp_codes,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw,
    int half,
    uint32_t* __restrict__ out_u32) {
    if (half_bpw == 6) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint32_t cw[12];
        if (half == 0) {
            uint4 v0, v1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
#else
            v0 = p4[0]; v1 = p4[1];
#endif
            cw[0] = v0.x; cw[1] = v0.y; cw[2] = v0.z; cw[3] = v0.w;
            cw[4] = v1.x; cw[5] = v1.y; cw[6] = v1.z; cw[7] = v1.w;
            uint32_t state = 0u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 3;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 3) | (word & 7u)) & 0xFFFFu;
                    const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                    w4 |= (b << (sub * 8));
                }
                out_u32[j] = w4;
            }
        } else {
            uint4 v1, v2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
#else
            v1 = p4[1]; v2 = p4[2];
#endif
            cw[4] = v1.x; cw[5] = v1.y; cw[6] = v1.z; cw[7] = v1.w;
            cw[8] = v2.x; cw[9] = v2.y; cw[10] = v2.z; cw[11] = v2.w;
            uint32_t state = 0u;
            #pragma unroll
            for (int p = 58; p < 64; ++p) {
                const int bit_pos = p * 3;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                state = ((state << 3) | (word & 7u)) & 0xFFFFu;
            }
            #pragma unroll
            for (int j = 16; j < 32; ++j) {
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 3;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 3) | (word & 7u)) & 0xFFFFu;
                    const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                    w4 |= (b << (sub * 8));
                }
                out_u32[j] = w4;
            }
        }
        return;
    }
    if (half_bpw == 10) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint32_t cw[20];
        if (half == 0) {
            uint4 v0, v1, v2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
#else
            v0 = p4[0]; v1 = p4[1]; v2 = p4[2];
#endif
            cw[0] = v0.x; cw[1] = v0.y; cw[2] = v0.z; cw[3] = v0.w;
            cw[4] = v1.x; cw[5] = v1.y; cw[6] = v1.z; cw[7] = v1.w;
            cw[8] = v2.x; cw[9] = v2.y; cw[10] = v2.z; cw[11] = v2.w;
            uint32_t state = 0u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 5;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 5) | (word & 31u)) & 0xFFFFu;
                    const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                    w4 |= (b << (sub * 8));
                }
                out_u32[j] = w4;
            }
        } else {
            uint4 v2, v3, v4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(p4 + 3));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4.x),"=r"(v4.y),"=r"(v4.z),"=r"(v4.w) : "l"(p4 + 4));
#else
            v2 = p4[2]; v3 = p4[3]; v4 = p4[4];
#endif
            cw[8] = v2.x; cw[9] = v2.y; cw[10] = v2.z; cw[11] = v2.w;
            cw[12] = v3.x; cw[13] = v3.y; cw[14] = v3.z; cw[15] = v3.w;
            cw[16] = v4.x; cw[17] = v4.y; cw[18] = v4.z; cw[19] = v4.w;
            uint32_t state = 0u;
            #pragma unroll
            for (int p = 60; p < 64; ++p) {
                const int bit_pos = p * 5;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                state = ((state << 5) | (word & 31u)) & 0xFFFFu;
            }
            #pragma unroll
            for (int j = 16; j < 32; ++j) {
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 5;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 5) | (word & 31u)) & 0xFFFFu;
                    const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                    w4 |= (b << (sub * 8));
                }
                out_u32[j] = w4;
            }
        }
        return;
    }
    if (half_bpw == 16) {
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes) + half * 4;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 v = q4[c];
            out_u32[half * 16 + c * 4 + 0] = v.x;
            out_u32[half * 16 + c * 4 + 1] = v.y;
            out_u32[half * 16 + c * 4 + 2] = v.z;
            out_u32[half * 16 + c * 4 + 3] = v.w;
        }
        return;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd  = half_bpw - k_even;
    const uint32_t m_even = (1u << k_even) - 1u;
    const uint32_t m_odd  = (1u << k_odd) - 1u;
    uint32_t state = 0u;
    int bit_pos = (half == 1) ? (24 * half_bpw) : 0;
    if (half == 1) {
        for (int p = 48; p < 64; ++p) {
            const int k = ((p & 1) == 0) ? k_even : k_odd;
            const uint32_t mask = ((p & 1) == 0) ? m_even : m_odd;
            const int wi = bit_pos >> 5;
            const int bi = bit_pos & 31;
            uint32_t word = grp_codes[wi] >> bi;
            if (bi + k > 32) word |= grp_codes[wi + 1] << (32 - bi);
            state = ((state << k) | (word & mask)) & 0xFFFFu;
            bit_pos += k;
        }
    }
    const int j_beg = half * 16;
    for (int jj = 0; jj < 16; ++jj) {
        const int j = j_beg + jj;
        uint32_t w4 = 0u;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = ((sub & 1) == 0) ? k_even : k_odd;
            const uint32_t mask = ((sub & 1) == 0) ? m_even : m_odd;
            const int wi = bit_pos >> 5;
            const int bi = bit_pos & 31;
            uint32_t word = grp_codes[wi] >> bi;
            if (bi + k > 32) word |= grp_codes[wi + 1] << (32 - bi);
            state = ((state << k) | (word & mask)) & 0xFFFFu;
            const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
            w4 |= (b << (sub * 8));
            bit_pos += k;
        }
        out_u32[j] = w4;
    }
}

// Generic + Fast-Unrolled FLIST 128-element group decoder + s32 dp4a dot product.
// Bit-exact 0-ULP match with CPU `decode_flist_group128_i8`.
__device__ __forceinline__ int32_t q4_flist_dp4a_group128(
    const uint32_t* __restrict__ grp_codes,
    const int32_t* __restrict__ sx_q_grp,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw) {
    if (half_bpw == 6) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2];
#endif
        const uint32_t cw[12] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w
        };
        uint32_t state = 0u;
        int32_t acc = 0;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t w4 = 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int bit_pos = (j * 4 + sub) * 3;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                state = ((state << 3) | (word & 7u)) & 0xFFFFu;
                const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                w4 |= (b << (sub * 8));
            }
            acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[j], acc);
        }
        return acc;
    }
    if (half_bpw == 10) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2, v3, v4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(p4 + 3));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4.x),"=r"(v4.y),"=r"(v4.z),"=r"(v4.w) : "l"(p4 + 4));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2]; v3 = p4[3]; v4 = p4[4];
#endif
        const uint32_t cw[20] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            v4.x, v4.y, v4.z, v4.w
        };
        uint32_t state = 0u;
        int32_t acc = 0;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t w4 = 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int bit_pos = (j * 4 + sub) * 5;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = cw[wi] >> bi;
                if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                state = ((state << 5) | (word & 31u)) & 0xFFFFu;
                const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
                w4 |= (b << (sub * 8));
            }
            acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[j], acc);
        }
        return acc;
    }
    if (half_bpw == 16) {
        int32_t acc = 0;
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = q4[c];
            acc = __dp4a(static_cast<int32_t>(v.x), sx_q_grp[c * 4 + 0], acc);
            acc = __dp4a(static_cast<int32_t>(v.y), sx_q_grp[c * 4 + 1], acc);
            acc = __dp4a(static_cast<int32_t>(v.z), sx_q_grp[c * 4 + 2], acc);
            acc = __dp4a(static_cast<int32_t>(v.w), sx_q_grp[c * 4 + 3], acc);
        }
        return acc;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd  = half_bpw - k_even;
    const uint32_t m_even = (1u << k_even) - 1u;
    const uint32_t m_odd  = (1u << k_odd) - 1u;
    uint32_t state = 0u;
    int32_t acc = 0;
    int bit_pos = 0;
    for (int j = 0; j < 32; ++j) {
        uint32_t w4 = 0u;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = ((sub & 1) == 0) ? k_even : k_odd;
            const uint32_t mask = ((sub & 1) == 0) ? m_even : m_odd;
            const int wi = bit_pos >> 5;
            const int bi = bit_pos & 31;
            uint32_t word = grp_codes[wi] >> bi;
            if (bi + k > 32) {
                word |= grp_codes[wi + 1] << (32 - bi);
            }
            const uint32_t sym = word & mask;
            state = ((state << k) | sym) & 0xFFFFu;
            const uint32_t b = static_cast<uint32_t>(s_lut_u8[(state * kWeylMult) >> 24]);
            w4 |= (b << (sub * 8));
            bit_pos += k;
        }
        acc = __dp4a(static_cast<int32_t>(w4), sx_q_grp[j], acc);
    }
    return acc;
}

// Bank-conflict-free (`s_lut4[64][32]`) + register-direct multi-token (`kCnt` in `{1, 2, 4}`)
// FLIST 128-element group decoder + `dp4a` dot product (`0-ULP == q4_flist_dp4a_group128`).
template <int kCnt>
__device__ __forceinline__ void q4_flist_dp4a_group128_t(
    const uint32_t* __restrict__ grp_codes,
    const uint4* __restrict__ xq0,
    const uint4* __restrict__ xq1,
    const uint4* __restrict__ xq2,
    const uint4* __restrict__ xq3,
    const uint32_t (* __restrict__ s_lut4)[32],
    int lane,
    int32_t half_bpw,
    int32_t& d0,
    int32_t& d1,
    int32_t& d2,
    int32_t& d3) {
    d0 = 0; d1 = 0; d2 = 0; d3 = 0;
    auto lut_byte = [&](uint32_t state) -> uint32_t {
        const uint32_t idx = (state * kWeylMult) >> 24;
        return __byte_perm(s_lut4[idx >> 2][lane], 0u, 0x4440u | (idx & 3u));
    };
    auto step4 = [&](int c, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        const uint4 x0 = xq0[c];
        d0 = __dp4a(static_cast<int32_t>(w0), static_cast<int32_t>(x0.x), d0);
        d0 = __dp4a(static_cast<int32_t>(w1), static_cast<int32_t>(x0.y), d0);
        d0 = __dp4a(static_cast<int32_t>(w2), static_cast<int32_t>(x0.z), d0);
        d0 = __dp4a(static_cast<int32_t>(w3), static_cast<int32_t>(x0.w), d0);
        if constexpr (kCnt >= 2) {
            const uint4 x1 = xq1[c];
            d1 = __dp4a(static_cast<int32_t>(w0), static_cast<int32_t>(x1.x), d1);
            d1 = __dp4a(static_cast<int32_t>(w1), static_cast<int32_t>(x1.y), d1);
            d1 = __dp4a(static_cast<int32_t>(w2), static_cast<int32_t>(x1.z), d1);
            d1 = __dp4a(static_cast<int32_t>(w3), static_cast<int32_t>(x1.w), d1);
        }
        if constexpr (kCnt >= 4) {
            const uint4 x2 = xq2[c];
            const uint4 x3 = xq3[c];
            d2 = __dp4a(static_cast<int32_t>(w0), static_cast<int32_t>(x2.x), d2);
            d2 = __dp4a(static_cast<int32_t>(w1), static_cast<int32_t>(x2.y), d2);
            d2 = __dp4a(static_cast<int32_t>(w2), static_cast<int32_t>(x2.z), d2);
            d2 = __dp4a(static_cast<int32_t>(w3), static_cast<int32_t>(x2.w), d2);
            d3 = __dp4a(static_cast<int32_t>(w0), static_cast<int32_t>(x3.x), d3);
            d3 = __dp4a(static_cast<int32_t>(w1), static_cast<int32_t>(x3.y), d3);
            d3 = __dp4a(static_cast<int32_t>(w2), static_cast<int32_t>(x3.z), d3);
            d3 = __dp4a(static_cast<int32_t>(w3), static_cast<int32_t>(x3.w), d3);
        }
    };

    if (half_bpw == 6) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2];
#endif
        const uint32_t cw[12] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w
        };
        uint32_t state = 0u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t w[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = c * 4 + u;
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 3;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 29) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 3) | (word & 7u)) & 0xFFFFu;
                    w4 |= (lut_byte(state) << (sub * 8));
                }
                w[u] = w4;
            }
            step4(c, w[0], w[1], w[2], w[3]);
        }
        return;
    }
    if (half_bpw == 10) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v0, v1, v2, v3, v4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x),"=r"(v0.y),"=r"(v0.z),"=r"(v0.w) : "l"(p4 + 0));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x),"=r"(v1.y),"=r"(v1.z),"=r"(v1.w) : "l"(p4 + 1));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v2.x),"=r"(v2.y),"=r"(v2.z),"=r"(v2.w) : "l"(p4 + 2));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v3.x),"=r"(v3.y),"=r"(v3.z),"=r"(v3.w) : "l"(p4 + 3));
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v4.x),"=r"(v4.y),"=r"(v4.z),"=r"(v4.w) : "l"(p4 + 4));
#else
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2]; v3 = p4[3]; v4 = p4[4];
#endif
        const uint32_t cw[20] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            v4.x, v4.y, v4.z, v4.w
        };
        uint32_t state = 0u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t w[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = c * 4 + u;
                uint32_t w4 = 0u;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int bit_pos = (j * 4 + sub) * 5;
                    const int wi = bit_pos >> 5;
                    const int bi = bit_pos & 31;
                    uint32_t word = cw[wi] >> bi;
                    if (bi > 27) word |= cw[wi + 1] << (32 - bi);
                    state = ((state << 5) | (word & 31u)) & 0xFFFFu;
                    w4 |= (lut_byte(state) << (sub * 8));
                }
                w[u] = w4;
            }
            step4(c, w[0], w[1], w[2], w[3]);
        }
        return;
    }
    if (half_bpw == 16) {
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = q4[c];
            step4(c, v.x, v.y, v.z, v.w);
        }
        return;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd  = half_bpw - k_even;
    const uint32_t m_even = (1u << k_even) - 1u;
    const uint32_t m_odd  = (1u << k_odd) - 1u;
    uint32_t state = 0u;
    int bit_pos = 0;
    for (int c = 0; c < 8; ++c) {
        uint32_t w[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w4 = 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k = ((sub & 1) == 0) ? k_even : k_odd;
                const uint32_t mask = ((sub & 1) == 0) ? m_even : m_odd;
                const int wi = bit_pos >> 5;
                const int bi = bit_pos & 31;
                uint32_t word = grp_codes[wi] >> bi;
                if (bi + k > 32) word |= grp_codes[wi + 1] << (32 - bi);
                state = ((state << k) | (word & mask)) & 0xFFFFu;
                w4 |= (lut_byte(state) << (sub * 8));
                bit_pos += k;
            }
            w[u] = w4;
        }
        step4(c, w[0], w[1], w[2], w[3]);
    }
}

__device__ __forceinline__ uint4 q4_ld_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 out;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 q4_ld_stream_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 out;
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(out.x), "=r"(out.y)
        : "l"(ptr));
    return out;
#else
    return *ptr;
#endif
}

// Branchless 0-ULP register PRMT decode of 4-bit NVFP4 E2M1 nibble (`{0,0.5,1,1.5,2,3,4,6}`) -> F32.
// Eliminates 16-way shared-memory LUT bank conflicts in both Decode and Prefill.
__device__ __forceinline__ float nvfp4_e2m1_prmt_f32(uint32_t nib) {
    const uint32_t hi8 = __byte_perm(0x3E3C3800u, 0x46444240u, nib & 7u) & 0xFFu;
    const uint16_t h16 = static_cast<uint16_t>((hi8 << 8) | ((nib & 8u) << 12));
    return f16_to_f32(h16);
}

} // namespace

// 1. Embed token (`BF16 [vocab, 2048]`) and tile into 4-stream HC state `[4, 2048]`.
// `step_meta[0] = tok_id` (device-resident so the entire decode step is CUDA Graph capturable).
extern "C" __global__ void q4_embed_hc4(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ step_meta,
    float* __restrict__ hc_out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kQ4D) return;
    const int tok_id = step_meta[0];
    const float v = bf16_to_f32(embed_bf16[static_cast<size_t>(tok_id) * kQ4D + d]);
    hc_out[0 * kQ4D + d] = v;
    hc_out[1 * kQ4D + d] = v;
    hc_out[2 * kQ4D + d] = v;
    hc_out[3 * kQ4D + d] = v;
}

// 2. High-bandwidth BF16 GEMV: `y[rows] = W_bf16[rows, cols] * x[cols]`.
// Grid: `(ceil(rows / 8), 1)`, Block: `256` (8 warps = 8 output rows per CTA).
// Optional post-op: `post_op == 0` linear, `1` SiLU(0.25*y) (HC down), `2` sigmoid(y) (HC up).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (post_op == 1) acc = silu_f32(acc * 0.25f);
        else if (post_op == 2) acc = sigmoid_f32(acc);
        y[r] = acc;
    }
}

// 2b. Small-rows BF16 GEMV (`rows <= 512`, `cols >= 2048`): 1 CTA (8 warps = 256 threads) per row
// to saturate all Blackwell SMs on `mix_down`, `router`, `in_proj_a/b`, `k/v_proj`, `shared_gate/up`.
// Grid: `(rows, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_small(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int post_op) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 wv = w4[i];
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[r] = tot;
    }
}

// 3. 4-Stream Hyper-Connection RMSNorm (+ optional branch residual add).
// Grid: `(4, 1)` (1 CTA per stream `s in 0..3`), Block: `256` (each thread handles 8 floats = 2048).
extern "C" __global__ void q4_hc_norm4(
    float* __restrict__ hc_state,          // [B, 4, 2048]
    const float* __restrict__ branch,      // [B, 2048] or nullptr
    const float* __restrict__ inj_weights, // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    int zero_centered) {
    const int s = blockIdx.x;
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x;
    const float w_inj = (branch && inj_weights) ? (2.0f * sigmoid_f32(inj_weights[t * 4u + s] * 0.25f)) : 0.0f;
    float* st = hc_state + t * kQ4HcD + s * kQ4D;
    float* dst = hc_normed + t * kQ4HcD + s * kQ4D;
    const float* br = branch ? (branch + t * kQ4D) : nullptr;
    const uint16_t* gm = gamma + s * kQ4D;

    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float v = st[d];
        if (br) {
            v = fmaf(w_inj, br[d], v);
            st[d] = v;
        }
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = warp_sum(tot);
    __shared__ float s_inv;
    if (tid == 0) s_inv = ptx_rsqrt_nr(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    __syncthreads();
    const float inv = s_inv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float g = bf16_to_f32(gm[d]);
        if (zero_centered) g += 1.0f;
        dst[d] = vals[i] * inv * g;
    }
}

// 4. Mix 4 HC streams into `[2048]` block input: `out[d] = 0.25 * sum_s sig_up[s,d] * hc_normed[s,d]`.
// Grid: `(8, 1)`, Block: `256`.
extern "C" __global__ void q4_hc_mix4(
    const float* __restrict__ hc_normed,   // [B, 4, 2048]
    const float* __restrict__ up_sig,      // [B, 4, 2048] (already sigmoid)
    float* __restrict__ out) {             // [B, 2048]
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (d >= kQ4D) return;
    const float* hn = hc_normed + t * kQ4HcD;
    const float* us = up_sig + t * kQ4HcD;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        acc = fmaf(us[s * kQ4D + d], hn[s * kQ4D + d], acc);
    }
    out[t * kQ4D + d] = acc * 0.25f;
}

// 5. Layer-1 PLE/Engram Gate + 4-Tap Depthwise Conv1d + Residual Add into `hc[4, 2048]`.
// Grid: `(4, 1)` (1 CTA per stream `s in 0..3`), Block: `256`.
extern "C" __global__ void q4_ple_gate_conv(
    float* __restrict__ hc_inout,          // [4, 2048]
    const float* __restrict__ key_raw,     // [4, 2048]
    const float* __restrict__ val_raw,     // [2048]
    const uint16_t* __restrict__ norm_k,   // [4, 2048]
    const uint16_t* __restrict__ norm_q,   // [4, 2048]
    const uint16_t* __restrict__ norm_c,   // [4, 2048]
    const uint16_t* __restrict__ conv_w,   // [4, 2048, 4]
    float* __restrict__ conv_hist4,        // [4, 4, 2048] ring buffer
    const int* __restrict__ step_meta,     // step_meta[1] = step_idx
    int zero_centered) {
    const int step_idx = step_meta[1];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int off = s * kQ4D;

    float k_v[8], q_v[8];
    float k_sq = 0.0f, q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        k_v[i] = key_raw[off + d];
        q_v[i] = hc_inout[off + d];
        k_sq = fmaf(k_v[i], k_v[i], k_sq);
        q_sq = fmaf(q_v[i], q_v[i], q_sq);
    }
    k_sq = warp_sum(k_sq);
    q_sq = warp_sum(q_sq);
    __shared__ float sk[8], sq_s[8], sd[8], sc[8];
    if ((tid & 31) == 0) { sk[tid >> 5] = k_sq; sq_s[tid >> 5] = q_sq; }
    __syncthreads();
    __shared__ float inv_k, inv_q, gate_s, inv_c;
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tk += sk[i]; tq += sq_s[i]; }
        inv_k = ptx_rsqrt_nr(tk * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
        inv_q = ptx_rsqrt_nr(tq * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float gk = bf16_to_f32(norm_k[off + d]) + (zero_centered ? 1.0f : 0.0f);
        float gq = bf16_to_f32(norm_q[off + d]) + (zero_centered ? 1.0f : 0.0f);
        dot = fmaf(k_v[i] * inv_k * gk, q_v[i] * inv_q * gq, dot);
    }
    dot = warp_sum(dot);
    if ((tid & 31) == 0) sd[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) td += sd[i];
        const float raw = td * 0.02209708691207961f; // 1 / sqrt(2048)
        const float signed_sqrt = copysignf(ptx_sqrt(fabsf(raw) + 1e-6f), raw);
        gate_s = sigmoid_f32(signed_sqrt);
    }
    __syncthreads();

    const int cur = step_idx & 3;
    const int p1  = (step_idx + 3) & 3;
    const int p2  = (step_idx + 2) & 3;
    const int p3  = (step_idx + 1) & 3;
    float v_gated[8], c_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float vg = gate_s * val_raw[d];
        v_gated[i] = vg;
        conv_hist4[cur * kQ4HcD + off + d] = vg;
        c_sq = fmaf(vg, vg, c_sq);
    }
    c_sq = warp_sum(c_sq);
    if ((tid & 31) == 0) sc[tid >> 5] = c_sq;
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tc += sc[i];
        inv_c = ptx_rsqrt_nr(tc * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float gc = bf16_to_f32(norm_c[off + d]) + (zero_centered ? 1.0f : 0.0f);
        const int wbase = (off + d) * 4;
        const float y0 = (step_idx >= 3 ? conv_hist4[p3 * kQ4HcD + off + d] : 0.0f) * bf16_to_f32(conv_w[wbase + 0]);
        const float y1 = (step_idx >= 2 ? conv_hist4[p2 * kQ4HcD + off + d] : 0.0f) * bf16_to_f32(conv_w[wbase + 1]);
        const float y2 = (step_idx >= 1 ? conv_hist4[p1 * kQ4HcD + off + d] : 0.0f) * bf16_to_f32(conv_w[wbase + 2]);
        const float y3 = v_gated[i] * bf16_to_f32(conv_w[wbase + 3]);
        const float conv_out = silu_f32((y0 + y1 + y2 + y3) * inv_c * gc);
        hc_inout[off + d] = q_v[i] + v_gated[i] + conv_out;
    }
}

// 6. Gated DeltaNet (`linear_attn`) single-token decode step:
//    `conv1d(8192, k=4) -> SiLU -> L2 norm(Q, K) -> FP32 state[32, 128, 128] update -> RMSNorm -> sigmoid(z)`
//    Coalesced float4 SSM state traversal: Grid `(32, 1)`, Block `256` (8 warps = 100% coalesced 128B).
extern "C" __global__ void __launch_bounds__(256, 4) q4_gdn_decode_step(
    const float* __restrict__ qkv_in,      // [8192] = [2048 Q, 2048 K, 4096 V]
    const float* __restrict__ z_in,        // [4096]
    const float* __restrict__ a_in,        // [32]
    const float* __restrict__ b_in,        // [32]
    const uint16_t* __restrict__ conv_w,   // [8192, 4] BF16
    const uint16_t* __restrict__ a_log,    // [32] BF16
    const uint16_t* __restrict__ dt_bias,  // [32] BF16
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ conv_state,        // [4, 8192] race-free 4-slot ring buffer
    float* __restrict__ ssm_state,         // [32, 128, 128] FP32
    float* __restrict__ out_4096,          // [4096]
    const int* __restrict__ step_meta) {   // step_meta[1] = conv_pos
    const int conv_pos = step_meta[1];
    const int hv = blockIdx.x;
    const int hk = hv >> 1;                // 16 K-heads -> 32 V-heads (2x repeat)
    const int tid = threadIdx.x;           // 0..255
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;             // 0..31

    __shared__ float sq[128], sk[128], sv_in[128], s_out[128], s_qnorm[4], s_knorm[4], s_onorm[4];

    if (tid < 128) {
        const int d = tid;
        const int p0 = (conv_pos + 1) & 3;
        const int p1 = (conv_pos + 2) & 3;
        const int p2 = (conv_pos + 3) & 3;
        const int pw = conv_pos & 3;

        auto apply_conv = [&](int ch, bool write_ring) -> float {
            const float c0 = conv_state[p0 * 8192 + ch];
            const float c1 = conv_state[p1 * 8192 + ch];
            const float c2 = conv_state[p2 * 8192 + ch];
            const float x  = qkv_in[ch];
            if (write_ring) {
                conv_state[pw * 8192 + ch] = x;
            }
            const int wb = ch * 4;
            const float sum = c0 * bf16_to_f32(conv_w[wb + 0])
                            + c1 * bf16_to_f32(conv_w[wb + 1])
                            + c2 * bf16_to_f32(conv_w[wb + 2])
                            + x  * bf16_to_f32(conv_w[wb + 3]);
            return silu_f32(sum);
        };

        const bool writer = (hv & 1) == 0;
        const float q_raw = apply_conv(hk * 128 + d, writer);
        const float k_raw = apply_conv(2048 + hk * 128 + d, writer);
        sv_in[d] = apply_conv(4096 + hv * 128 + d, true);

        float q2 = warp_sum(q_raw * q_raw);
        float k2 = warp_sum(k_raw * k_raw);
        if (lane == 0) { s_qnorm[warp] = q2; s_knorm[warp] = k2; }
        sq[d] = q_raw;
        sk[d] = k_raw;
    }
    __syncthreads();

    if (tid < 128) {
        const float q_tot = s_qnorm[0] + s_qnorm[1] + s_qnorm[2] + s_qnorm[3];
        const float k_tot = s_knorm[0] + s_knorm[1] + s_knorm[2] + s_knorm[3];
        const float inv_q = ptx_rsqrt_nr(q_tot + 1e-6f) * 0.08838834764831845f; // * 1/sqrt(128)
        const float inv_k = ptx_rsqrt_nr(k_tot + 1e-6f);
        sq[tid] *= inv_q;
        sk[tid] *= inv_k;
    }
    __syncthreads();

    const float g_decay = ptx_exp(-ptx_exp(bf16_to_f32(a_log[hv])) * softplus_f32(a_in[hv] + bf16_to_f32(dt_bias[hv])));
    const float beta = sigmoid_f32(b_in[hv]);

    // 8 warps cooperate across 128 rows: each warp owns 16 rows, 32 lanes read 128 floats coalesced via float4!
    const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(sq)[lane];
    float* s_head = ssm_state + static_cast<size_t>(hv) * 128 * 128;

    #pragma unroll 2
    for (int r = warp; r < 128; r += 8) {
        float4* s4 = reinterpret_cast<float4*>(s_head + r * 128);
        float4 sv = s4[lane];
        sv.x *= g_decay; sv.y *= g_decay; sv.z *= g_decay; sv.w *= g_decay;
        float p = fmaf(sv.x, k4.x, fmaf(sv.y, k4.y, fmaf(sv.z, k4.z, sv.w * k4.w)));
        const float pred = warp_sum(p);
        const float delta = (sv_in[r] - pred) * beta;
        sv.x = fmaf(delta, k4.x, sv.x);
        sv.y = fmaf(delta, k4.y, sv.y);
        sv.z = fmaf(delta, k4.z, sv.z);
        sv.w = fmaf(delta, k4.w, sv.w);
        s4[lane] = sv;
        float o = fmaf(sv.x, q4.x, fmaf(sv.y, q4.y, fmaf(sv.z, q4.z, sv.w * q4.w)));
        const float ov = warp_sum(o);
        if (lane == 0) s_out[r] = ov;
    }
    __syncthreads();

    if (tid < 128) {
        const float o_val = s_out[tid];
        float o2 = warp_sum(o_val * o_val);
        if (lane == 0) s_onorm[warp] = o2;
    }
    __syncthreads();

    if (tid < 128) {
        const float o_inv = ptx_rsqrt_nr((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(norm_w[tid]);
        out_4096[hv * 128 + tid] = (s_out[tid] * o_inv * gw) * sigmoid_f32(z_in[hv * 128 + tid]);
    }
}

// 7. Full-Attention QSA: Q/K RMSNorm + Partial RoPE (64 dims) + KV Cache Write (FP16 or INT8).
// Grid: `(18, B)` (16 Q-heads + 2 KV-heads across `B >= 1` tokens via `blockIdx.y`), Block: `256`.
extern "C" __global__ void q4_qsa_norm_rope_kv_write(
    const float* __restrict__ q_proj_8192, // [B, 16, 512] interleaved (256 Q + 256 gate)
    const float* __restrict__ k_proj_512,  // [B, 2, 256]
    const float* __restrict__ v_proj_512,  // [B, 2, 256]
    const uint16_t* __restrict__ q_norm_w, // [256] BF16
    const uint16_t* __restrict__ k_norm_w, // [256] BF16
    const float* __restrict__ inv_freq32,  // [32]
    float* __restrict__ q_out_4096,        // [B, 16, 256]
    float* __restrict__ q_gate_4096,       // [B, 16, 256]
    void* __restrict__ k_cache,            // [cap, 2, 256] fp16 or int8
    void* __restrict__ v_cache,            // [cap, 2, 256] fp16 or int8
    uint16_t* __restrict__ k_scales,       // [cap, 2] or nullptr (FP16 mode)
    uint16_t* __restrict__ v_scales,       // [cap, 2] or nullptr
    const int* __restrict__ step_meta,     // step_meta[bt * 2 + 1] = pos
    int kv_int8,
    int zero_centered) {
    const size_t bt = blockIdx.y;
    const int pos = step_meta[bt * 2 + 1];
    q_proj_8192 += bt * 8192u;
    k_proj_512  += bt * 512u;
    v_proj_512  += bt * 512u;
    q_out_4096  += bt * 4096u;
    q_gate_4096 += bt * 4096u;
    const int blk = blockIdx.x;
    const int d = threadIdx.x;             // 0..255
    __shared__ float s_buf[256], s_red[8];

    if (blk < kQ4QsaNQ) {
        const float qv = q_proj_8192[blk * 512 + d];
        const float gv = q_proj_8192[blk * 512 + 256 + d];
        q_gate_4096[blk * 256 + d] = sigmoid_f32(gv);
        float q2 = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = q2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(q_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = qv * inv * gw;
        __syncthreads();
        float out = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            ptx_sincos_reduced(ang, &s, &c);
            const float x0 = s_buf[pair];
            const float x1 = s_buf[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out_4096[blk * 256 + d] = out;
    } else {
        const int hkv = blk - kQ4QsaNQ;
        const float kv = k_proj_512[hkv * 256 + d];
        const float vv = v_proj_512[hkv * 256 + d];
        float k2 = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = k2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(k_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = kv * inv * gw;
        __syncthreads();
        float k_rot = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            ptx_sincos_reduced(ang, &s, &c);
            const float x0 = s_buf[pair];
            const float x1 = s_buf[pair + 32];
            k_rot = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        const size_t dst_off = (static_cast<size_t>(pos) * kQ4QsaNKV + hkv) * 256 + d;
        if (!kv_int8) {
            reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_rot);
            reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(vv);
        } else {
            float km = warp_max(fabsf(k_rot));
            float vm = warp_max(fabsf(vv));
            __shared__ float skm[8], svm[8];
            if ((d & 31) == 0) { skm[d >> 5] = km; svm[d >> 5] = vm; }
            __syncthreads();
            float kmax = 1e-6f, vmax = 1e-6f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { kmax = fmaxf(kmax, skm[i]); vmax = fmaxf(vmax, svm[i]); }
            const float ks = kmax * (1.0f / 127.0f);
            const float vs = vmax * (1.0f / 127.0f);
            const float inv_ks = 127.0f * ptx_rcp_nr(kmax);
            const float inv_vs = 127.0f * ptx_rcp_nr(vmax);
            if (d == 0) {
                k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
            }
            const int lane = d & 31;
            const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot * inv_ks, -127.0f), 127.0f))));
            const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv * inv_vs, -127.0f), 127.0f))));
            const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
            const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
            const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
            const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
            const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
            const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(k_cache)[dst_off >> 2] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                reinterpret_cast<uint32_t*>(v_cache)[dst_off >> 2] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }
    }
}

// 8a. Flash-Decoding Split-KV QSA Decode (GQA 8Q:1KV warp-per-head, Dense or Sparse Top-512 Blocks!).
// Grid: `(2, 32, B)` (2 KV heads x 32 KV splits x `B >= 1` tokens), Block: `256`.
constexpr int kQ4QsaSplits = 32;
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_decode(
    const float* __restrict__ q_4096,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ split_out,           // [B, 32, 16, 256]
    float* __restrict__ split_ml,            // [B, 32, 16, 2] -> (m, l)
    const int* __restrict__ step_meta,       // seq_len = step_meta[bt * 2 + 1] + 1
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) { // nullptr or [B, 512]
    const size_t bt = blockIdx.z;
    const int seq_len = step_meta[bt * 2 + 1] + 1;
    q_4096    += bt * 4096u;
    split_out += bt * (kQ4QsaSplits * kQ4QsaNQ * 256u);
    split_ml  += bt * (kQ4QsaSplits * kQ4QsaNQ * 2u);
    if (sel_blocks != nullptr) sel_blocks += bt * 512u;
    const int hkv = blockIdx.x;              // 0..1
    const int sp = blockIdx.y;               // 0..31
    const int tid = threadIdx.x;
    const int warp = tid >> 5;               // 0..7 -> Q-head within KV group
    const int lane = tid & 31;               // 0..31 -> 8 dims/lane (32*8 = 256)
    const int hq = hkv * 8 + warp;

    const int n_blocks = seq_len >> 2;
    const bool use_sparse = (sel_blocks != nullptr) && (n_blocks > 512);
    const int eff_len = use_sparse ? (2048 + (seq_len & 3)) : seq_len;

    const int chunk = (eff_len + 31) >> 5;
    const int i_beg = sp * chunk;
    const int i_end = (i_beg + chunk < eff_len) ? (i_beg + chunk) : eff_len;

    if (i_beg >= i_end) {
        if (lane == 0) {
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = -__int_as_float(0x7f800000);
            split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
        }
        return;
    }

    float qv[8], acc[8];
    const float* q_ptr = q_4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = q_ptr[lane * 8 + i];
        acc[i] = 0.0f;
    }

    float m = -__int_as_float(0x7f800000);
    float l = 0.0f;
    const float scale = 0.0625f;

    __shared__ float sK[256], sV[256];

    for (int it = i_beg; it < i_end; ++it) {
        const int t = use_sparse
            ? ((it < 2048) ? (sel_blocks[it >> 2] * 4 + (it & 3)) : ((n_blocks << 2) + (it - 2048)))
            : it;
        const size_t base_off = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 256;
        if (!kv_int8) {
            sK[tid] = f16_to_f32(reinterpret_cast<const uint16_t*>(k_cache)[base_off + tid]);
            sV[tid] = f16_to_f32(reinterpret_cast<const uint16_t*>(v_cache)[base_off + tid]);
        } else {
            const float ks = f16_to_f32(k_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            const float vs = f16_to_f32(v_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            if (tid < 64) {
                const uint32_t kw = reinterpret_cast<const uint32_t*>(k_cache)[(base_off >> 2) + tid];
                const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[(base_off >> 2) + tid];
                sK[tid * 4 + 0] = static_cast<float>(static_cast<int8_t>(kw & 0xFFu)) * ks;
                sK[tid * 4 + 1] = static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)) * ks;
                sK[tid * 4 + 2] = static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)) * ks;
                sK[tid * 4 + 3] = static_cast<float>(static_cast<int8_t>((kw >> 24) & 0xFFu)) * ks;
                sV[tid * 4 + 0] = static_cast<float>(static_cast<int8_t>(vw & 0xFFu)) * vs;
                sV[tid * 4 + 1] = static_cast<float>(static_cast<int8_t>((vw >> 8) & 0xFFu)) * vs;
                sV[tid * 4 + 2] = static_cast<float>(static_cast<int8_t>((vw >> 16) & 0xFFu)) * vs;
                sV[tid * 4 + 3] = static_cast<float>(static_cast<int8_t>((vw >> 24) & 0xFFu)) * vs;
            }
        }
        __syncthreads();

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], sK[lane * 8 + i], dot);
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m, score);
        const float exp_old = ptx_exp(m - m_new);
        const float exp_cur = ptx_exp(score - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], exp_old, exp_cur * sV[lane * 8 + i]);
        l = fmaf(l, exp_old, exp_cur);
        m = m_new;
        __syncthreads();
    }

    float* dst = split_out + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = acc[i];
    if (lane == 0) {
        split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = m;
        split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = l;
    }
}

// 8b. Flash-Decoding Split-KV Merge + Q-Gate Multiply. Grid: `(16, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_reduce(
    const float* __restrict__ split_out,     // [B, 32, 16, 256]
    const float* __restrict__ split_ml,      // [B, 32, 16, 2]
    const float* __restrict__ q_gate_4096,   // [B, 16, 256]
    float* __restrict__ out_4096) {          // [B, 16, 256]
    const size_t bt = blockIdx.y;
    split_out   += bt * (kQ4QsaSplits * kQ4QsaNQ * 256u);
    split_ml    += bt * (kQ4QsaSplits * kQ4QsaNQ * 2u);
    q_gate_4096 += bt * 4096u;
    out_4096    += bt * 4096u;
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    float m_max = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int sp = 0; sp < kQ4QsaSplits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) m_max = fmaxf(m_max, split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < kQ4QsaSplits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) {
            const float w = ptx_exp(split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] - m_max);
            acc = fmaf(w, split_out[(static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256 + d], acc);
            l_tot = fmaf(w, l, l_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? ptx_rcp_nr(l_tot) : 0.0f;
    out_4096[hq * 256 + d] = (acc * inv_l) * q_gate_4096[hq * 256 + d];
}

// 9. 256-Expert Top-8 Router (256-thread parallel softmax + warp-parallel top-8 renormalization).
// Grid: `(1, 1)`, Block: `256` (1 thread per expert).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_router_top8(
    const float* __restrict__ logits_256,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_weights) {
    const int e = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;
    const float v = logits_256[e];

    __shared__ float s_wm[8], s_ws[8];
    __shared__ float s_bv[8];
    __shared__ int s_bi[8];
    __shared__ float s_topw[kQ4TopK];

    // Parallel max
    float wm = warp_max(v);
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    float mx = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_wm[i]);

    // Parallel exp & sum
    float p = ptx_exp(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    p *= ptx_rcp_nr(sum);

    // 8-round warp-parallel Top-8 selection (exact lowest-index tie-break)
    bool picked = false;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        float cv = picked ? -1.0f : p;
        int ci = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (lane == 0) { s_bv[warp] = cv; s_bi[warp] = ci; }
        __syncthreads();
        float bv = s_bv[0];
        int bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        if (e == bi) picked = true;
        if (e == 0) {
            top8_ids[k] = bi;
            s_topw[k] = bv;
        }
        __syncthreads();
    }
    if (e < kQ4TopK) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < kQ4TopK; ++k) wsum += s_topw[k];
        const float inv = (wsum > 0.0f) ? ptx_rcp_nr(wsum) : 1.0f;
        top8_weights[e] = s_topw[e] * inv;
    }
}

// 10a. Native BF16 Top-8 MoE Up+Gate+SwiGLU: `mid[8, 512]`.
// Grid: `(64, 8)` (64 × 8 = 512 rows, 8 experts), Block: `256` (8 warps = 8 rows).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_bf16_up_swiglu(
    const uint16_t* __restrict__ gate_up_bf16, // [256, 1024, 2048]
    const float* __restrict__ x_2048,
    const int* __restrict__ top8_ids,
    float* __restrict__ mid_8x512) {
    const int k = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4MoeFf) return;
    const int exp = top8_ids[k];

    const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
    const uint4* wg4 = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(r) * kQ4D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
    const float4* x4 = reinterpret_cast<const float4*>(x_2048);

    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < (kQ4D >> 3); i += 32) {
        const uint4 g = wg4[i], u = wu4[i];
        const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
        ag = fmaf(bf16_to_f32(g.x & 0xFFFFu), x0.x, ag); au = fmaf(bf16_to_f32(u.x & 0xFFFFu), x0.x, au);
        ag = fmaf(bf16_to_f32(g.x >> 16),     x0.y, ag); au = fmaf(bf16_to_f32(u.x >> 16),     x0.y, au);
        ag = fmaf(bf16_to_f32(g.y & 0xFFFFu), x0.z, ag); au = fmaf(bf16_to_f32(u.y & 0xFFFFu), x0.z, au);
        ag = fmaf(bf16_to_f32(g.y >> 16),     x0.w, ag); au = fmaf(bf16_to_f32(u.y >> 16),     x0.w, au);
        ag = fmaf(bf16_to_f32(g.z & 0xFFFFu), x1.x, ag); au = fmaf(bf16_to_f32(u.z & 0xFFFFu), x1.x, au);
        ag = fmaf(bf16_to_f32(g.z >> 16),     x1.y, ag); au = fmaf(bf16_to_f32(u.z >> 16),     x1.y, au);
        ag = fmaf(bf16_to_f32(g.w & 0xFFFFu), x1.z, ag); au = fmaf(bf16_to_f32(u.w & 0xFFFFu), x1.z, au);
        ag = fmaf(bf16_to_f32(g.w >> 16),     x1.w, ag); au = fmaf(bf16_to_f32(u.w >> 16),     x1.w, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        mid_8x512[k * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// 10b. Native BF16 Top-8 MoE Down + Weighted Reduce + Shared Expert Add: `out[2048]`.
// Grid: `(256, 1)` (256 × 8 = 2048 rows), Block: `256` (8 warps = 8 rows).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_bf16_down_reduce(
    const uint16_t* __restrict__ down_bf16,    // [256, 2048, 512]
    const float* __restrict__ mid_8x512,
    const int* __restrict__ top8_ids,
    const float* __restrict__ top8_weights,
    const float* __restrict__ shared_out_2048,
    const float* __restrict__ shared_gate_1,
    float* __restrict__ out_2048) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4D) return;

    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(
            down_bf16 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf);
        const float4* x4 = reinterpret_cast<const float4*>(mid_8x512 + k * kQ4MoeFf);
        float acc = 0.0f;
        for (int i = lane; i < (kQ4MoeFf >> 3); i += 32) {
            const uint4 wv = w4[i];
            const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
            acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_to_f32(wv.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_to_f32(wv.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_to_f32(wv.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_to_f32(wv.w >> 16),     x1.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) total = fmaf(top8_weights[k], acc, total);
    }
    if (lane == 0) {
        const float sg = sigmoid_f32(shared_gate_1[0]);
        out_2048[r] = fmaf(sg, shared_out_2048[r], total);
    }
}

// 11a. FWHT-128 + INT8 Activation Quantization for FLIST v2 (`cols` multiple of 128).
// Grid: `(cols / 128, batch)`, Block: `32` (1 warp per 128-element group).
extern "C" __global__ void q4_flist_quant_act_fwht128(
    const float* __restrict__ x_in,        // [batch, cols]
    int32_t* __restrict__ x_q_out,         // [batch, cols / 4] packed 4x int8
    float* __restrict__ x_scale_out,       // [batch, cols / 128]
    int cols) {
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = b * cols + g * 128 + lane * 4;
    float a0 = x_in[base + 0], a1 = x_in[base + 1], a2 = x_in[base + 2], a3 = x_in[base + 3];
    fwht128_warp4(a0, a1, a2, a3, lane);
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a0 * inv)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a1 * inv)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a2 * inv)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(a3 * inv)));
    x_q_out[b * (cols >> 2) + g * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    if (lane == 0) x_scale_out[b * (cols >> 7) + g] = sc;
}

// 11b. Native FLIST v2 (`8.0 / 5.0 / 3.5 bpw`, VRAM or HostPinned) Top-8 MoE Up+Gate+SwiGLU.
// Grid: `(64, 8)` (512 rows × 8 experts), Block: `256` (1 thread per output row × 8? No: 8 rows/CTA, 32 threads/row).
// Actually 1 thread per output row? Even better: 16 groups (`2048/128`) → 16 threads per row (16 rows/CTA = 256 threads),
// Grid: `(32, 8)`! Each thread decodes 1 group (128 weights) with zero register pressure!
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_flist_up_swiglu(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const uint8_t* __restrict__ lut256,
    const int32_t* __restrict__ x_q,       // [16 * 32]
    const float* __restrict__ x_sc,        // [16]
    const int* __restrict__ top8_ids,
    float* __restrict__ mid_8x512) {
    __shared__ uint32_t s_lut4[64][32];
    __shared__ int32_t sx_q[16 * 32];
    __shared__ float sx_sc[16];
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int kl = (threadIdx.x >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    sx_q[threadIdx.x] = x_q[threadIdx.x];
    sx_q[threadIdx.x + 256] = x_q[threadIdx.x + 256];
    if (threadIdx.x < 16) sx_sc[threadIdx.x] = x_sc[threadIdx.x];
    __syncthreads();

    const int k = blockIdx.y;
    const int exp = top8_ids[k];
    const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
    const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;

    const int row_in_cta = threadIdx.x >> 4; // 0..15
    const int g = threadIdx.x & 15;          // 0..15 (16 groups = 2048 cols)
    const int r = blockIdx.x * 16 + row_in_cta;
    if (r >= kQ4MoeFf) return;

    const int rg = r;
    const int ru = kQ4MoeFf + r;
    const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * grp_words;
    const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * grp_words;
    const uint4* xq4 = reinterpret_cast<const uint4*>(sx_q + g * 32);
    int32_t dg = 0, du = 0, tmp1 = 0, tmp2 = 0, tmp3 = 0;
    q4_flist_dp4a_group128_t<1>(cg, xq4, xq4, xq4, xq4, s_lut4, lane, half_bpw, dg, tmp1, tmp2, tmp3);
    q4_flist_dp4a_group128_t<1>(cu, xq4, xq4, xq4, xq4, s_lut4, lane, half_bpw, du, tmp1, tmp2, tmp3);

    const float qg = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
    const float qu = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
    float ag = static_cast<float>(dg) * qg * sx_sc[g];
    float au = static_cast<float>(du) * qu * sx_sc[g];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, off);
        au += __shfl_xor_sync(0xffffffffu, au, off);
    }
    if (g == 0) {
        ag *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg];
        au *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru];
        mid_8x512[k * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// 11c. Native FLIST v2 Top-8 MoE Down + Reduce + Shared (8-Expert Parallel Warp, 0-ULP Exact).
// Each warp (`32` lanes = `8` experts `k=0..7` x `4` groups `g=0..3`) computes 1 output row in parallel!
// Grid: `(256, 1)` (256 CTAs x 8 warps = 2048 rows, 8x higher CTA parallelism!), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_flist_down_reduce(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const uint8_t* __restrict__ lut256,
    const int32_t* __restrict__ mid_q,     // [8, 4 * 32]
    const float* __restrict__ mid_sc,      // [8, 4]
    const int* __restrict__ top8_ids,
    const float* __restrict__ top8_weights,
    const float* __restrict__ shared_out_2048,
    const float* __restrict__ shared_gate_1,
    float* __restrict__ out_2048) {
    __shared__ uint32_t s_lut4[64][32];
    __shared__ int32_t sx_q[8 * 4 * 32];
    __shared__ float sx_sc[8 * 4];
    const int warp = threadIdx.x >> 5;       // 0..7
    const int lane = threadIdx.x & 31;       // 0..31
    #pragma unroll
    for (int kl = warp; kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sx_q[i * 256 + threadIdx.x] = mid_q[i * 256 + threadIdx.x];
    if (threadIdx.x < 32) sx_sc[threadIdx.x] = mid_sc[threadIdx.x];
    __syncthreads();

    const int r = blockIdx.x * 8 + warp;     // 0..2047
    if (r >= kQ4D) return;

    const int k = lane >> 2;                 // 0..7 (all 8 experts in parallel!)
    const int g = lane & 3;                  // 0..3 (all 4 groups in parallel!)
    const int exp = top8_ids[k];
    const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
    const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
    const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(r) * 4u + g) * grp_words;
    const uint4* mq4 = reinterpret_cast<const uint4*>(sx_q + (k * 4 + g) * 32);
    int32_t dot = 0, tmp1 = 0, tmp2 = 0, tmp3 = 0;
    q4_flist_dp4a_group128_t<1>(cw, mq4, mq4, mq4, mq4, s_lut4, lane, half_bpw, dot, tmp1, tmp2, tmp3);
    const float q8 = static_cast<float>(q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + r) * 4u + g));
    float a = static_cast<float>(dot) * q8 * sx_sc[k * 4 + g];
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a *= w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];

    // Fold k = 0..7 in exact sequential order on lane 0 (0-ULP identical!)
    float total = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < kQ4TopK; ++kk) {
        const float ak = __shfl_sync(0xffffffffu, a, kk * 4);
        if (lane == 0) total = fmaf(top8_weights[kk], ak, total);
    }
    if (lane == 0) {
        const float sg = sigmoid_f32(shared_gate_1[0]);
        out_2048[r] = fmaf(sg, shared_out_2048[r], total);
    }
}

// 12. Shared expert SwiGLU (`mid[512] = silu(gate[512]) * up[512]`).
extern "C" __global__ void q4_shared_swiglu(
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kQ4MoeFf) out[i] = silu_f32(g_in[i]) * u_in[i];
}

// 13. Deterministic argmax over `logits[B, 248,320]`.
// Grid: `(1, B)`, Block: `256`.
extern "C" __global__ void q4_argmax_vocab(
    const float* __restrict__ logits,
    int* __restrict__ out_id) {
    const size_t bt = blockIdx.y;
    logits += bt * kQ4Vocab;
    const int tid = threadIdx.x;
    float best_v = -__int_as_float(0x7f800000);
    int best_i = 0;
    for (int i = tid; i < kQ4Vocab; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bi = si[0];
        for (int i = 1; i < 256; ++i) {
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        }
        out_id[bt] = bi;
    }
}

// 14. On-the-fly Q8 Symmetric Per-Row GEMV via SMEM Block-128 INT8 `__dp4a` (`cols <= 4096`).
// Grid: `(ceil(rows / 8), 1)`, Block: `256` (8 warps = 8 output rows/CTA).
// 0-ULP identical to `q4_q8_gemv_c4`!
extern "C" __global__ void __launch_bounds__(256, 4) q4_q8_gemv(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int post_op) {
    __shared__ int32_t sx_q[1024];   // max cols=4096 -> 1024 int32
    __shared__ float sx_sc[32];      // max 32 blocks of 128

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = cols >> 7;
    for (int g = warp; g < n_blk; g += 8) {
        const float4 xv = reinterpret_cast<const float4*>(x + g * 128 + lane * 4)[0];
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        amax = warp_max(amax);
        const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
        if (lane == 0) sx_sc[g] = sc;
        const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
        const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
        const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
        const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
        sx_q[g * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    __syncthreads();

    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r) * cols);
    const int n16 = cols >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const int g = i >> 3;
        int32_t dot = __dp4a(static_cast<int32_t>(wv.x), sx_q[i * 4 + 0], 0);
        dot = __dp4a(static_cast<int32_t>(wv.y), sx_q[i * 4 + 1], dot);
        dot = __dp4a(static_cast<int32_t>(wv.z), sx_q[i * 4 + 2], dot);
        dot = __dp4a(static_cast<int32_t>(wv.w), sx_q[i * 4 + 3], dot);
        acc = fmaf(static_cast<float>(dot), sx_sc[g], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        acc *= row_scales[r];
        if (post_op == 1) acc = silu_f32(acc * 0.25f);
        else if (post_op == 2) acc = sigmoid_f32(acc);
        y[r] = acc;
    }
}

// 15a. Official FP8 E4M3 (`128x128` block `weight_scale_inv`) Top-8 MoE Up+Gate+SwiGLU.
// `gate_up_fp8`: `[256, 1024, 2048]` U8 (E4M3), `gate_up_sc`: `[256, 8, 16]` F32.
// Grid: `(64, 8)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_fp8_up_swiglu(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const float* __restrict__ x_2048,
    const int* __restrict__ top8_ids,
    float* __restrict__ mid_8x512) {
    const int k = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4MoeFf) return;
    const int exp = top8_ids[k];

    const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
    const uint4* wg4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(r) * kQ4D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
    const float* sc_g = gate_up_sc + (static_cast<size_t>(exp) * 8u + (r >> 7)) * 16u;
    const float* sc_u = gate_up_sc + (static_cast<size_t>(exp) * 8u + 4u + (r >> 7)) * 16u;
    const float4* x4 = reinterpret_cast<const float4*>(x_2048);

    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < (kQ4D >> 4); i += 32) {
        const int cb = i >> 3; // 8 * 16 = 128 cols per FP8 block
        const float sg = sc_g[cb];
        const float su = sc_u[cb];
        const uint4 g = wg4[i], u = wu4[i];
        float pg = 0.0f, pu = 0.0f;
        float g0, g1, g2, g3, u0, u1, u2, u3;
        {
            const float4 xv = x4[i * 4 + 0];
            fp8x4_e4m3_to_f32x4(g.x, g0, g1, g2, g3);
            fp8x4_e4m3_to_f32x4(u.x, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 1];
            fp8x4_e4m3_to_f32x4(g.y, g0, g1, g2, g3);
            fp8x4_e4m3_to_f32x4(u.y, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 2];
            fp8x4_e4m3_to_f32x4(g.z, g0, g1, g2, g3);
            fp8x4_e4m3_to_f32x4(u.z, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 3];
            fp8x4_e4m3_to_f32x4(g.w, g0, g1, g2, g3);
            fp8x4_e4m3_to_f32x4(u.w, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        ag = fmaf(pg, sg, ag);
        au = fmaf(pu, su, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        mid_8x512[k * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// 15b. Official FP8 E4M3 (`128x128` block `weight_scale_inv`) Top-8 MoE Down + Weighted Reduce + Shared.
// `down_fp8`: `[256, 2048, 512]` U8 (E4M3), `down_sc`: `[256, 16, 4]` F32.
// Grid: `(256, 1)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_fp8_down_reduce(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const float* __restrict__ mid_8x512,
    const int* __restrict__ top8_ids,
    const float* __restrict__ top8_weights,
    const float* __restrict__ shared_out_2048,
    const float* __restrict__ shared_gate_1,
    float* __restrict__ out_2048) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4D) return;

    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        // 512 bytes = 32 lanes * 16 bytes -> 1 single coalesced uint4 load per lane per expert!
        const uint4* w4 = reinterpret_cast<const uint4*>(
            down_fp8 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf);
        const float* sc = down_sc + (static_cast<size_t>(exp) * 16u + (r >> 7)) * 4u;
        const float4* x4 = reinterpret_cast<const float4*>(mid_8x512 + k * kQ4MoeFf);
        const float s = sc[lane >> 3];
        const uint4 wv = w4[lane];
        const float4 x0 = x4[lane * 4 + 0], x1 = x4[lane * 4 + 1], x2 = x4[lane * 4 + 2], x3 = x4[lane * 4 + 3];
        float w0, w1, w2, w3, w4f, w5, w6, w7, w8, w9, wa, wb, wc, wd, we, wf;
        fp8x4_e4m3_to_f32x4(wv.x, w0, w1, w2, w3);
        fp8x4_e4m3_to_f32x4(wv.y, w4f, w5, w6, w7);
        fp8x4_e4m3_to_f32x4(wv.z, w8, w9, wa, wb);
        fp8x4_e4m3_to_f32x4(wv.w, wc, wd, we, wf);
        float p = 0.0f;
        p = fmaf(w0, x0.x, p); p = fmaf(w1, x0.y, p); p = fmaf(w2, x0.z, p); p = fmaf(w3, x0.w, p);
        p = fmaf(w4f, x1.x, p); p = fmaf(w5, x1.y, p); p = fmaf(w6, x1.z, p); p = fmaf(w7, x1.w, p);
        p = fmaf(w8, x2.x, p); p = fmaf(w9, x2.y, p); p = fmaf(wa, x2.z, p); p = fmaf(wb, x2.w, p);
        p = fmaf(wc, x3.x, p); p = fmaf(wd, x3.y, p); p = fmaf(we, x3.z, p); p = fmaf(wf, x3.w, p);
        const float acc = warp_sum(p * s);
        if (lane == 0) total = fmaf(top8_weights[k], acc, total);
    }
    if (lane == 0) {
        const float sg = sigmoid_f32(shared_gate_1[0]);
        out_2048[r] = fmaf(sg, shared_out_2048[r], total);
    }
}

// ============================================================================
// Phase 2 (v2.4.2): Batched Blackwell Tensor Core Prefill Suite (`B <= 256`)
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t q4_pack_bf16x2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    uint32_t a = __float_as_uint(lo) >> 16;
    uint32_t b = __float_as_uint(hi) >> 16;
    return (a & 0xFFFFu) | (b << 16);
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t q4_pack_f16x2(float lo, float hi) {
    const uint32_t a = static_cast<uint32_t>(f32_to_f16(lo));
    const uint32_t b = static_cast<uint32_t>(f32_to_f16(hi));
    return a | (b << 16);
}

__device__ __forceinline__ void q4_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint8_t q4_f32_to_e4m3_sw(float v) {
    if (!(v == v)) return 0x7Fu;
    const uint32_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = fabsf(v);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (av < (1.0f / 1024.0f)) return static_cast<uint8_t>(sign);
    if (av < (1.0f / 64.0f)) {
        const uint32_t m = static_cast<uint32_t>(__float2int_rn(av * 512.0f));
        return static_cast<uint8_t>(sign | (m & 0x7Fu));
    }
    const uint32_t bits = __float_as_uint(av);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 120;
    uint32_t mant = ((bits >> 19) + 1u) >> 1;
    if (mant >= 8u) { mant = 0u; exp += 1; }
    if (exp >= 15 && mant == 7u) mant = 6u;
    if (exp > 15) { exp = 15; mant = 6u; }
    if (exp <= 0) return static_cast<uint8_t>(sign);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | (mant & 7u));
}

__device__ __forceinline__ uint32_t q4_pack_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v0), "f"(v1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v2), "f"(v3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    return static_cast<uint32_t>(q4_f32_to_e4m3_sw(v0))
        | (static_cast<uint32_t>(q4_f32_to_e4m3_sw(v1)) << 8)
        | (static_cast<uint32_t>(q4_f32_to_e4m3_sw(v2)) << 16)
        | (static_cast<uint32_t>(q4_f32_to_e4m3_sw(v3)) << 24);
#endif
}

// Full-rate Blackwell `sm_120a` / `sm_121a` `mxf8f6f4` FP8 Tensor Core MMA (`581 TOP/s` on PRO 5000,
// bypasses 0.5x plain-FP8 cap on GeForce `sm_120` via neutral `0x7Fu = 1.0f` UE8M0 scale!).
__device__ __forceinline__ void q4_mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const uint32_t* sa_r0, const uint32_t* sa_r1,
    const uint32_t* sb_c0, const uint32_t* sb_c1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    (void)sa_r0; (void)sa_r1; (void)sb_c0; (void)sb_c1;
    constexpr unsigned short z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z), "h"(z));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    (void)sa_r0; (void)sa_r1; (void)sb_c0; (void)sb_c1;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    auto dot32 = [](const uint32_t* pa, const uint32_t* pb) -> float {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wa = pa[w], wb = pb[w];
            s = fmaf(fp8_e4m3_to_f32(wa & 0xFFu), fp8_e4m3_to_f32(wb & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 8) & 0xFFu), fp8_e4m3_to_f32((wb >> 8) & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 16) & 0xFFu), fp8_e4m3_to_f32((wb >> 16) & 0xFFu), s);
            s = fmaf(fp8_e4m3_to_f32((wa >> 24) & 0xFFu), fp8_e4m3_to_f32((wb >> 24) & 0xFFu), s);
        }
        return s;
    };
    d0 += dot32(sa_r0, sb_c0);
    d1 += dot32(sa_r0, sb_c1);
    d2 += dot32(sa_r1, sb_c0);
    d3 += dot32(sa_r1, sb_c1);
#endif
}

__device__ __forceinline__ void q4_cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

} // namespace

// P1. Batched Embed -> HC `[B, 4, 2048]`. Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void q4_pf_embed_hc4(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ tok_ids,
    float* __restrict__ hc_out,
    int B) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (t >= B || d >= kQ4D) return;
    const int tok = tok_ids[t];
    const float v = bf16_to_f32(embed_bf16[static_cast<size_t>(tok) * kQ4D + d]);
    float* dst = hc_out + static_cast<size_t>(t) * kQ4HcD;
    dst[0 * kQ4D + d] = v;
    dst[1 * kQ4D + d] = v;
    dst[2 * kQ4D + d] = v;
    dst[3 * kQ4D + d] = v;
}

// P2. Batched Blackwell Tensor Core BF16 GEMM (v2.5.1 128-bit uint4/float4 Vectorized, 4 CTAs/SM):
// `Y[M, N] = X_f32[M, K] * W_bf16[N, K]^T`.
// Tile: `BM=64, BN=64, BK=32`, Block: `128` (4 warps: 2x2 warp grid, 32x32/warp).
// SMEM: 10.0 KiB -> 4 CTAs/SM high occupancy across all N (including N=256, 512).
// Grid: `(ceil(N/64), ceil(M/64))`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_bf16_gemm_tc(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const float* __restrict__ x_f32,     // [M, K]
    float* __restrict__ y_f32,           // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0 or 32
    const int wn = (warp & 1) * 32;  // 0 or 32
    const int gid = lane >> 2;       // 0..7
    const int tid4 = lane & 3;       // 0..3

    __shared__ uint32_t sA[64][20];
    __shared__ uint32_t sB[64][20];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sA[64][16 u32]: 512 float4 loads -> 4 per thread (128-bit coalesced!)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 3;      // 0..63
            const int c4 = idx & 7;      // 0..7
            const int gm = bm + r;
            const int gk = k0 + c4 * 4;
            uint32_t a0 = 0u, a1 = 0u;
            if (gm < M && gk + 3 < K) {
                const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(gm) * K + gk)[0];
                a0 = q4_pack_bf16x2(xv.x, xv.y);
                a1 = q4_pack_bf16x2(xv.z, xv.w);
            }
            sA[r][c4 * 2 + 0] = a0;
            sA[r][c4 * 2 + 1] = a1;
        }
        // Load sB[64][16 u32]: 256 uint4 loads -> 2 per thread (128-bit coalesced!)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 2;      // 0..63
            const int c4 = idx & 3;      // 0..3
            const int gn = bn + r;
            const int gk = k0 + c4 * 8;
            uint4 wv = {0u, 0u, 0u, 0u};
            if (gn < N && gk + 7 < K) {
                wv = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(gn) * K + gk)[0];
            }
            sB[r][c4 * 4 + 0] = wv.x;
            sB[r][c4 * 4 + 1] = wv.y;
            sB[r][c4 * 4 + 2] = wv.z;
            sB[r][c4 * 4 + 3] = wv.w;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[rm + gid][ko + tid4];
                a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[rn + gid][ko + tid4];
                const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r0) * N + c0] = apply_post(acc[im][in][0]);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r0) * N + c0 + 1] = apply_post(acc[im][in][1]);
            }
            if (r1 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r1) * N + c0] = apply_post(acc[im][in][2]);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r1) * N + c0 + 1] = apply_post(acc[im][in][3]);
            }
        }
    }
}

// P2a-vec. Fast F32 -> BF16x2 vector converter (`n_u32 = total_floats / 2`).
// Grid: `(ceil(n_u32 / 1024), 1)`, Block: `256` (1 float4 = 2 u32 per thread, `n_f4 = total_floats / 4`).
extern "C" __global__ void q4_pf_f32_to_bf16_vec(
    const float* __restrict__ src_f32,
    uint32_t* __restrict__ dst_bf16x2,
    int n_f4) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n_f4) return;
    const float4 v = reinterpret_cast<const float4*>(src_f32)[idx];
    uint2 out;
    out.x = q4_pack_bf16x2(v.x, v.y);
    out.y = q4_pack_bf16x2(v.z, v.w);
    reinterpret_cast<uint2*>(dst_bf16x2)[idx] = out;
}

// P2-128. 2-CTAs/SM 2-Stage `cp.async.cg` Batched Blackwell Tensor Core BF16 GEMM (`BM=64, BN=128, BK=32`).
// SMEM: `30,720 B = 30.00 KiB <= 31 KiB` -> `2 CTAs/SM` (`8 warps/SM`) inside `64 KiB` carveout (`64 KiB` L1 intact!),
// `2x` CTAs at `N=256/512` (zero idle SMs on 110-SM PRO 5000!), plus optional fused `y_bf16` output (`STACK: 0`).
// Grid: `(N / 128, ceil(M / 64))`, Block: `128` (4 warps: 2 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_bf16_gemm_tc_128(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    const uint16_t* __restrict__ x_bf16, // [M, K]
    float* __restrict__ y_f32,           // [M, N]
    uint16_t* __restrict__ y_bf16,       // [M, N] BF16 or nullptr
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;         // 0..127
    const int warp = tid >> 5;           // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;     // 0, 32
    const int wn = (warp & 1) * 64;      // 0, 64
    const int gid = lane >> 2;           // 0..7
    const int tid4 = lane & 3;           // 0..3

    __shared__ uint32_t sA[2][64][20];   // 10,240 B
    __shared__ uint32_t sB[2][128][20];  // 20,480 B (Total = 30,720 B = 30.00 KiB -> 2 CTAs/SM!)

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_stages = K >> 5;
    auto stage_load = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255 (`64` rows x `4` 16B chunks)
            const int r = idx >> 2;        // 0..63
            const int c4 = idx & 3;        // 0..3 (8 bf16 = 16B)
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(&sA[stg][r][c4 * 4], x_bf16 + static_cast<size_t>(gm) * K + k0 + c4 * 8);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511 (`128` rows x `4` 16B chunks)
            const int r = idx >> 2;        // 0..127
            const int c4 = idx & 3;
            const int gn = bn + r;
            q4_cp_async_16B(&sB[stg][r][c4 * 4], w_bf16 + static_cast<size_t>(gn) * K + k0 + c4 * 8);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        if (st + 1 < n_stages) {
            stage_load((st + 1) & 1, (st + 1) * 32);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[cur][rm + gid][ko + tid4];
                a_reg[im][1] = sA[cur][rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[cur][rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[cur][rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[cur][rn + gid][ko + tid4];
                const uint32_t b1 = sB[cur][rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k16_bf16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float v0 = apply_post(acc[im][in][0]);
                const float v1 = apply_post(acc[im][in][1]);
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) = make_float2(v0, v1);
                if (y_bf16) {
                    *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r0) * N + c0) = q4_pack_bf16x2(v0, v1);
                }
            }
            if (r1 < M) {
                const float v2 = apply_post(acc[im][in][2]);
                const float v3 = apply_post(acc[im][in][3]);
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) = make_float2(v2, v3);
                if (y_bf16) {
                    *reinterpret_cast<uint32_t*>(y_bf16 + static_cast<size_t>(r1) * N + c0) = q4_pack_bf16x2(v2, v3);
                }
            }
        }
    }
}

// P2b-q. Per-row Block-128 INT8 Activation Quantizer (`[M, cols] -> x_q_i32 [M, cols/4], x_sc [M, cols/128]`).
// Grid: `(cols / 128, M)`, Block: `32` (1 warp per 128-float block; quantizes `x` ONCE instead of per `bn` tile!).
extern "C" __global__ void q4_pf_q8_quant_act(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ x_q_i32,
    float* __restrict__ x_sc,
    int cols) {
    const int cb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_cb = cols >> 7;
    const float4 xv = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(m) * cols + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_sc[static_cast<size_t>(m) * n_cb + cb] = sc;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
    x_q_i32[static_cast<size_t>(m) * (cols >> 2) + cb * 32 + lane] =
        static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// P2b-128. 2-CTAs/SM 2-Stage `cp.async.cg` Batched Blackwell INT8 Tensor Core Q8 Dense GEMM
// (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=128, BK=64`, `30,976 B = 30.25 KiB <= 31 KiB` SMEM -> `2 CTAs/SM`, `64 KiB` L1 intact!).
// Reads pre-quantized `x_q_i32 [M, K/4]` + `x_sc [M, K/128]` (eliminating 128x redundant SIMT quantization!).
// Grid: `(N / 128, ceil(M / 64))`, Block: `128` (4 warps: 2 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_q8_gemm_tc_128(
    const int8_t* __restrict__ w_i8,      // [N, K]
    const float* __restrict__ row_sc,     // [N]
    const int32_t* __restrict__ x_q_i32,  // [M, K / 4]
    const float* __restrict__ x_sc,       // [M, K / 128]
    float* __restrict__ y_f32,            // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;          // 0..127
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;      // 0, 32
    const int wn = (warp & 1) * 64;       // 0, 64
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int n_cb = K >> 7;

    __shared__ uint32_t sA[2][64][20];    // 10,240 B (16 u32 = 64 s8 + 4 pad)
    __shared__ uint32_t sB[2][128][20];   // 20,480 B
    __shared__ float s_xsc[64];           //    256 B (Total = 30,976 B = 30.25 KiB -> 2 CTAs/SM!)

    float acc[2][8][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 8; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_stages = K >> 6;          // K / 64
    auto stage_load = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128; // 0..255
            const int r = idx >> 2;        // 0..63
            const int c4 = idx & 3;        // 0..3 (16 B = 4 u32)
            const int gm = (bm + r < M) ? (bm + r) : (M - 1);
            q4_cp_async_16B(
                &sA[stg][r][c4 * 4],
                reinterpret_cast<const uint8_t*>(x_q_i32) + static_cast<size_t>(gm) * K + k0 + c4 * 16);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511
            const int r = idx >> 2;        // 0..127
            const int c4 = idx & 3;
            const int gn = bn + r;
            q4_cp_async_16B(
                &sB[stg][r][c4 * 4],
                w_i8 + static_cast<size_t>(gn) * K + k0 + c4 * 16);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    stage_load(0, 0);
    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        if (st + 1 < n_stages) {
            stage_load((st + 1) & 1, (st + 1) * 64);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
        }
        if ((st & 1) == 0 && tid < 64) {
            const int gm = bm + tid;
            s_xsc[tid] = (gm < M) ? x_sc[static_cast<size_t>(gm) * n_cb + (st >> 1)] : 0.0f;
        }
        __syncthreads();

        int32_t d_sub[2][8][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 8; ++in)
                d_sub[im][in][0] = d_sub[im][in][1] = d_sub[im][in][2] = d_sub[im][in][3] = 0;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[cur][rm + gid][ko + tid4];
                a_reg[im][1] = sA[cur][rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[cur][rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[cur][rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[cur][rn + gid][ko + tid4];
                const uint32_t b1 = sB[cur][rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k32_s8(
                        d_sub[im][in][0], d_sub[im][in][1], d_sub[im][in][2], d_sub[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const float sx0 = s_xsc[wm + im * 16 + gid];
            const float sx1 = s_xsc[wm + im * 16 + gid + 8];
            #pragma unroll
            for (int in = 0; in < 8; ++in) {
                acc[im][in][0] = fmaf(static_cast<float>(d_sub[im][in][0]), sx0, acc[im][in][0]);
                acc[im][in][1] = fmaf(static_cast<float>(d_sub[im][in][1]), sx0, acc[im][in][1]);
                acc[im][in][2] = fmaf(static_cast<float>(d_sub[im][in][2]), sx1, acc[im][in][2]);
                acc[im][in][3] = fmaf(static_cast<float>(d_sub[im][in][3]), sx1, acc[im][in][3]);
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v, int col) -> float {
        v *= row_sc[col];
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r0) * N + c0) =
                    make_float2(apply_post(acc[im][in][0], c0), apply_post(acc[im][in][1], c0 + 1));
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(y_f32 + static_cast<size_t>(r1) * N + c0) =
                    make_float2(apply_post(acc[im][in][2], c0), apply_post(acc[im][in][3], c0 + 1));
            }
        }
    }
}

// P2b. Batched Blackwell INT8 Tensor Core Q8 Dense GEMM (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=64, BK=128`).
// Quantizes activations per-row per-128-block in SMEM + raw `uint4` INT8 weight loads (`581 TOP/s` INT8 TC!).
// Grid: `(ceil(N/64), ceil(M/64))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_q8_gemm_tc(
    const int8_t* __restrict__ w_i8,     // [N, K]
    const float* __restrict__ row_sc,    // [N]
    const float* __restrict__ x_f32,     // [M, K]
    float* __restrict__ y_f32,           // [M, N]
    int M, int N, int K, int post_op) {
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];
    __shared__ uint32_t sB[64][36];
    __shared__ float s_xsc[64];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 128) {
        // 4 warps quantize 64 rows x 128 floats (16 iterations of 4 rows) into sA[64][32] + s_xsc[64]
        for (int r = warp; r < 64; r += 4) {
            const int gm = bm + r;
            float4 xv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gm < M && k0 + lane * 4 + 3 < K) {
                xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(gm) * K + k0 + lane * 4)[0];
            }
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) s_xsc[r] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            sA[r][lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        // 128 threads load 64 rows x 128 int8 = 512 uint4 -> 4 uint4 per thread!
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128; // 0..511
            const int r = idx >> 3;        // 0..63
            const int c4 = idx & 7;        // 0..7 (16 bytes = 4 u32)
            const int gn = bn + r;
            const int gk = k0 + c4 * 16;
            uint4 wv = {0u, 0u, 0u, 0u};
            if (gn < N && gk + 15 < K) {
                wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(gn) * K + gk));
            }
            sB[r][c4 * 4 + 0] = wv.x;
            sB[r][c4 * 4 + 1] = wv.y;
            sB[r][c4 * 4 + 2] = wv.z;
            sB[r][c4 * 4 + 3] = wv.w;
        }
        __syncthreads();

        int32_t d_blk[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                d_blk[im][in][0] = d_blk[im][in][1] = d_blk[im][in][2] = d_blk[im][in][3] = 0;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ko = kk * 8;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int rm = wm + im * 16;
                a_reg[im][0] = sA[rm + gid][ko + tid4];
                a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rn = wn + in * 8;
                const uint32_t b0 = sB[rn + gid][ko + tid4];
                const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    q4_mma_m16n8k32_s8(
                        d_blk[im][in][0], d_blk[im][in][1], d_blk[im][in][2], d_blk[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const float sx0 = s_xsc[wm + im * 16 + gid];
            const float sx1 = s_xsc[wm + im * 16 + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[im][in][0] = fmaf(static_cast<float>(d_blk[im][in][0]), sx0, acc[im][in][0]);
                acc[im][in][1] = fmaf(static_cast<float>(d_blk[im][in][1]), sx0, acc[im][in][1]);
                acc[im][in][2] = fmaf(static_cast<float>(d_blk[im][in][2]), sx1, acc[im][in][2]);
                acc[im][in][3] = fmaf(static_cast<float>(d_blk[im][in][3]), sx1, acc[im][in][3]);
            }
        }
        __syncthreads();
    }

    auto apply_post = [&](float v, int col) -> float {
        v *= row_sc[col];
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r0) * N + c0] = apply_post(acc[im][in][0], c0);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r0) * N + c0 + 1] = apply_post(acc[im][in][1], c0 + 1);
            }
            if (r1 < M) {
                if (c0 < N) y_f32[static_cast<size_t>(r1) * N + c0] = apply_post(acc[im][in][2], c0);
                if (c0 + 1 < N) y_f32[static_cast<size_t>(r1) * N + c0 + 1] = apply_post(acc[im][in][3], c0 + 1);
            }
        }
    }
}

// P3. 128-bit Vectorized Batched 4-Stream HC RMSNorm (+ fused BF16 output). Grid: `(4, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_norm4(
    float* __restrict__ hc_state,          // [B, 4, 2048]
    const float* __restrict__ branch,      // [B, 2048] or nullptr
    const float* __restrict__ inj_weights, // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    uint16_t* __restrict__ hc_normed_bf16, // [B, 4, 2048] BF16 or nullptr
    int zero_centered) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;           // 0..255 (`float4` x 2 = 2048 floats!)
    const float w_inj = (branch && inj_weights)
        ? (2.0f * sigmoid_f32(inj_weights[t * 4 + s] * 0.25f)) : 0.0f;
    float4* st4 = reinterpret_cast<float4*>(hc_state + static_cast<size_t>(t) * kQ4HcD + s * kQ4D);
    float4* dst4 = reinterpret_cast<float4*>(hc_normed + static_cast<size_t>(t) * kQ4HcD + s * kQ4D);
    uint2* dst_b2 = hc_normed_bf16
        ? reinterpret_cast<uint2*>(hc_normed_bf16 + static_cast<size_t>(t) * kQ4HcD + s * kQ4D)
        : nullptr;
    const float4* br4 = branch ? reinterpret_cast<const float4*>(branch + static_cast<size_t>(t) * kQ4D) : nullptr;
    const uint2* gm2 = reinterpret_cast<const uint2*>(gamma + s * kQ4D);

    float4 v0 = st4[tid];
    float4 v1 = st4[tid + 256];
    if (br4) {
        const float4 b0 = br4[tid];
        const float4 b1 = br4[tid + 256];
        v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
        v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
        st4[tid] = v0;
        st4[tid + 256] = v1;
    }

    float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)))
             + fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)));
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = ptx_rsqrt_nr(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    const float ir = inv_rms;
    const float zadd = zero_centered ? 1.0f : 0.0f;
    {
        const uint2 g = gm2[tid];
        const float4 y0 = make_float4(
            v0.x * ir * (bf16_to_f32(g.x & 0xFFFFu) + zadd),
            v0.y * ir * (bf16_to_f32(g.x >> 16) + zadd),
            v0.z * ir * (bf16_to_f32(g.y & 0xFFFFu) + zadd),
            v0.w * ir * (bf16_to_f32(g.y >> 16) + zadd));
        dst4[tid] = y0;
        if (dst_b2) dst_b2[tid] = make_uint2(q4_pack_bf16x2(y0.x, y0.y), q4_pack_bf16x2(y0.z, y0.w));
    }
    {
        const uint2 g = gm2[tid + 256];
        const float4 y1 = make_float4(
            v1.x * ir * (bf16_to_f32(g.x & 0xFFFFu) + zadd),
            v1.y * ir * (bf16_to_f32(g.x >> 16) + zadd),
            v1.z * ir * (bf16_to_f32(g.y & 0xFFFFu) + zadd),
            v1.w * ir * (bf16_to_f32(g.y >> 16) + zadd));
        dst4[tid + 256] = y1;
        if (dst_b2) dst_b2[tid + 256] = make_uint2(q4_pack_bf16x2(y1.x, y1.y), q4_pack_bf16x2(y1.z, y1.w));
    }
}

// P4. 128-bit Vectorized Batched 4-Stream HC Mix (+ fused BF16 output). Grid: `(2, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_hc_mix4(
    const float* __restrict__ hc_normed,   // [B, 4, 2048]
    const float* __restrict__ mix_up_out,  // [B, 4, 2048]
    const float* __restrict__ block_inj,   // [B, 4] or nullptr
    float* __restrict__ x_out,             // [B, 2048]
    uint16_t* __restrict__ x_bf16_out,     // [B, 2048] BF16 or nullptr
    float* __restrict__ inj_out) {         // [B, 4] or nullptr
    const int d4 = blockIdx.x * 256 + threadIdx.x; // 0..511 (`512 * 4 = 2048` floats!)
    const int t = blockIdx.y;
    if (d4 >= (kQ4D >> 2)) return;
    const float4* hn4 = reinterpret_cast<const float4*>(hc_normed + static_cast<size_t>(t) * kQ4HcD);
    const float4* mu4 = reinterpret_cast<const float4*>(mix_up_out + static_cast<size_t>(t) * kQ4HcD);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float4 h = hn4[s * (kQ4D >> 2) + d4];
        const float4 m = mu4[s * (kQ4D >> 2) + d4];
        sum.x = fmaf(m.x, h.x, sum.x);
        sum.y = fmaf(m.y, h.y, sum.y);
        sum.z = fmaf(m.z, h.z, sum.z);
        sum.w = fmaf(m.w, h.w, sum.w);
    }
    const float4 out4 = make_float4(sum.x * 0.25f, sum.y * 0.25f, sum.z * 0.25f, sum.w * 0.25f);
    reinterpret_cast<float4*>(x_out + static_cast<size_t>(t) * kQ4D)[d4] = out4;
    if (x_bf16_out) {
        reinterpret_cast<uint2*>(x_bf16_out + static_cast<size_t>(t) * kQ4D)[d4] =
            make_uint2(q4_pack_bf16x2(out4.x, out4.y), q4_pack_bf16x2(out4.z, out4.w));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4 && inj_out && block_inj) {
        inj_out[t * 4 + threadIdx.x] = block_inj[t * 4 + threadIdx.x];
    }
}

// P4-fused. 3-CTAs/SM Tensor Core Fused `mix_up [8192, 256]` + `sigmoid` + 4-Stream `hc_mix4` + BF16 Output!
// Eliminates `22 GB` of `pf_hc_up` FP32 DRAM writes/reads per 4K prefill + all 81 `pf_hc_mix4` launches!
// SMEM: `18,432 B = 18.00 KiB <= 20.3 KiB` -> `3 CTAs/SM` (`12 warps/SM`, `64 KiB` L1 intact, `STACK: 0`).
// Grid: `(32, ceil(M / 64))` (`bd = blockIdx.x * 64` in `0..2047`), Block: `128` (`4` warps: `2x2` `32x32`).
extern "C" __global__ void __launch_bounds__(128, 3) q4_pf_hc_up_mix4_tc(
    const uint16_t* __restrict__ w_up_bf16,    // [4 * 2048, 256] BF16
    const uint16_t* __restrict__ hc_low_bf16,  // [M, 256] BF16
    const float* __restrict__ hc_normed,       // [M, 4, 2048] FP32
    const float* __restrict__ block_inj,       // [M, 4] or nullptr
    float* __restrict__ x_out,                 // [M, 2048] FP32
    uint16_t* __restrict__ x_bf16_out,         // [M, 2048] BF16 or nullptr
    float* __restrict__ inj_out,               // [M, 4] or nullptr
    int M) {
    const int bd = blockIdx.x * 64;            // 0..1984 (`64` channels of `kQ4D = 2048`)
    const int bm = blockIdx.y * 64;
    const int tid = threadIdx.x;               // 0..127
    const int warp = tid >> 5;                 // 0..3
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;           // 0, 32
    const int wn = (warp & 1) * 32;            // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];            // 9,216 B (`64` rows x `64` bf16 = `32` u32 + `4` pad)
    __shared__ uint32_t sB[64][36];            // 9,216 B (`18,432 B` total -> 3 CTAs/SM!)

    float out_sum[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            out_sum[im][in][0] = out_sum[im][in][1] = out_sum[im][in][2] = out_sum[im][in][3] = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float acc[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im)
            #pragma unroll
            for (int in = 0; in < 4; ++in)
                acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

        const uint16_t* w_s = w_up_bf16 + static_cast<size_t>(s * kQ4D + bd) * 256u;

        #pragma unroll 1
        for (int kb = 0; kb < 4; ++kb) {
            const int k0 = kb * 64;
            #pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int idx = tid + ld * 128; // 0..511 (`64` rows x `8` uint4)
                const int r = idx >> 3;         // 0..63
                const int c8 = idx & 7;         // 0..7
                const int gm = bm + r;
                const uint4 av = (gm < M)
                    ? reinterpret_cast<const uint4*>(hc_low_bf16 + static_cast<size_t>(gm) * 256u + k0 + c8 * 8)[0]
                    : make_uint4(0u, 0u, 0u, 0u);
                sA[r][c8 * 4 + 0] = av.x;
                sA[r][c8 * 4 + 1] = av.y;
                sA[r][c8 * 4 + 2] = av.z;
                sA[r][c8 * 4 + 3] = av.w;
                const uint4 bv = q4_ld_stream_u4(
                    reinterpret_cast<const uint4*>(w_s + static_cast<size_t>(r) * 256u + k0 + c8 * 8));
                sB[r][c8 * 4 + 0] = bv.x;
                sB[r][c8 * 4 + 1] = bv.y;
                sB[r][c8 * 4 + 2] = bv.z;
                sB[r][c8 * 4 + 3] = bv.w;
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int rm = wm + im * 16;
                    a_reg[im][0] = sA[rm + gid][ko + tid4];
                    a_reg[im][1] = sA[rm + gid + 8][ko + tid4];
                    a_reg[im][2] = sA[rm + gid][ko + tid4 + 4];
                    a_reg[im][3] = sA[rm + gid + 8][ko + tid4 + 4];
                }
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    const uint32_t b0 = sB[rn + gid][ko + tid4];
                    const uint32_t b1 = sB[rn + gid][ko + tid4 + 4];
                    #pragma unroll
                    for (int im = 0; im < 2; ++im) {
                        q4_mma_m16n8k16_bf16(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = bm + wm + im * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int c0 = bd + wn + in * 8 + tid4 * 2;
                if (r0 < M) {
                    const float2 h0 = *reinterpret_cast<const float2*>(
                        hc_normed + static_cast<size_t>(r0) * kQ4HcD + s * kQ4D + c0);
                    out_sum[im][in][0] = fmaf(sigmoid_f32(acc[im][in][0]), h0.x, out_sum[im][in][0]);
                    out_sum[im][in][1] = fmaf(sigmoid_f32(acc[im][in][1]), h0.y, out_sum[im][in][1]);
                }
                if (r1 < M) {
                    const float2 h1 = *reinterpret_cast<const float2*>(
                        hc_normed + static_cast<size_t>(r1) * kQ4HcD + s * kQ4D + c0);
                    out_sum[im][in][2] = fmaf(sigmoid_f32(acc[im][in][2]), h1.x, out_sum[im][in][2]);
                    out_sum[im][in][3] = fmaf(sigmoid_f32(acc[im][in][3]), h1.y, out_sum[im][in][3]);
                }
            }
        }
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int r0 = bm + wm + im * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bd + wn + in * 8 + tid4 * 2;
            if (r0 < M) {
                const float y0 = out_sum[im][in][0] * 0.25f;
                const float y1 = out_sum[im][in][1] * 0.25f;
                *reinterpret_cast<float2*>(x_out + static_cast<size_t>(r0) * kQ4D + c0) = make_float2(y0, y1);
                if (x_bf16_out) {
                    *reinterpret_cast<uint32_t*>(x_bf16_out + static_cast<size_t>(r0) * kQ4D + c0) = q4_pack_bf16x2(y0, y1);
                }
            }
            if (r1 < M) {
                const float y2 = out_sum[im][in][2] * 0.25f;
                const float y3 = out_sum[im][in][3] * 0.25f;
                *reinterpret_cast<float2*>(x_out + static_cast<size_t>(r1) * kQ4D + c0) = make_float2(y2, y3);
                if (x_bf16_out) {
                    *reinterpret_cast<uint32_t*>(x_bf16_out + static_cast<size_t>(r1) * kQ4D + c0) = q4_pack_bf16x2(y2, y3);
                }
            }
        }
    }

    if (blockIdx.x == 0 && inj_out && block_inj) {
        for (int i = tid; i < 64 * 4; i += 128) {
            const int gm = bm + (i >> 2);
            if (gm < M) {
                inj_out[gm * 4 + (i & 3)] = block_inj[gm * 4 + (i & 3)];
            }
        }
    }
}

// P4b. High-Occupancy Batched Small-N BF16 Projection (`N <= 32`, e.g., `block_inj` N=4, `a/b` N=32, `sh_gate` N=1).
// Reads cached `x_bf16` when non-null (cutting activation DRAM bandwidth by 50% across 80 `K=8192` `block_inj` calls!).
// Grid: `(N, ceil(M / 8))`, Block: `256` = 8 tokens/CTA.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_bf16_small_n(
    const uint16_t* __restrict__ w_bf16,   // [N, K]
    const float* __restrict__ x_f32,       // [M, K]
    const uint16_t* __restrict__ x_bf16,   // [M, K] BF16 or nullptr
    float* __restrict__ y_f32,             // [M, N]
    int M, int N, int K, int post_op) {
    const int n = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.y * 8 + warp;
    if (n >= N || m >= M) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n) * K);
    const int n8 = K >> 3;
    float acc = 0.0f;
    if (x_bf16) {
        const uint4* xb4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
        for (int i = lane; i < n8; i += 32) {
            const uint4 wv = w4[i];
            const uint4 xv = xb4[i];
            acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(xv.x & 0xFFFFu), acc);
            acc = fmaf(bf16_to_f32(wv.x >> 16),     bf16_to_f32(xv.x >> 16),     acc);
            acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(xv.y & 0xFFFFu), acc);
            acc = fmaf(bf16_to_f32(wv.y >> 16),     bf16_to_f32(xv.y >> 16),     acc);
            acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(xv.z & 0xFFFFu), acc);
            acc = fmaf(bf16_to_f32(wv.z >> 16),     bf16_to_f32(xv.z >> 16),     acc);
            acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(xv.w & 0xFFFFu), acc);
            acc = fmaf(bf16_to_f32(wv.w >> 16),     bf16_to_f32(xv.w >> 16),     acc);
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
        for (int i = lane; i < n8; i += 32) {
            const uint4 wv = w4[i];
            const float4 xv0 = x4[i * 2 + 0];
            const float4 xv1 = x4[i * 2 + 1];
            acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
            acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
            acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
            acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
            acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
            acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
            acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
            acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (post_op == 1) acc = silu_f32(acc * 0.25f);
        else if (post_op == 2) acc = sigmoid_f32(acc);
        y_f32[static_cast<size_t>(m) * N + n] = acc;
    }
}

// P5a. 2D Token-Parallel Layer-1 PLE Gate + Norm Step 1 (`0-ULP` exact, `4 * B` CTAs vs `4` CTAs!).
// Overwrites `key_raw [B, 4, 2048]` with `gated [B, 4, 2048]` and writes `inv_c_out [B, 4]`.
// Grid: `(4, B)`, Block: `256`.
extern "C" __global__ void q4_pf_ple_gate_conv(
    const float* __restrict__ hc_in,       // [B, 4, 2048]
    float* __restrict__ key_gated_inout,   // [B, 4, 2048] (in: key_raw, out: gated)
    const float* __restrict__ val_raw,     // [B, 2048]
    const uint16_t* __restrict__ norm_k,   // [4, 2048]
    const uint16_t* __restrict__ norm_q,   // [4, 2048]
    float* __restrict__ inv_c_out,         // [B, 4]
    int zero_centered) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int off = s * kQ4D;
    __shared__ float sk[8], sq_s[8], sd[8], sc[8];
    __shared__ float inv_k, inv_q, gate_s;

    const float* hc_t = hc_in + static_cast<size_t>(t) * kQ4HcD + off;
    float* kg_t = key_gated_inout + static_cast<size_t>(t) * kQ4HcD + off;
    const float* vr_t = val_raw + static_cast<size_t>(t) * kQ4D;

    float k_v[8], q_v[8];
    float k_sq = 0.0f, q_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        k_v[i] = kg_t[d];
        q_v[i] = hc_t[d];
        k_sq = fmaf(k_v[i], k_v[i], k_sq);
        q_sq = fmaf(q_v[i], q_v[i], q_sq);
    }
    k_sq = warp_sum(k_sq);
    q_sq = warp_sum(q_sq);
    if ((tid & 31) == 0) { sk[tid >> 5] = k_sq; sq_s[tid >> 5] = q_sq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tk += sk[i]; tq += sq_s[i]; }
        inv_k = ptx_rsqrt_nr(tk * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
        inv_q = ptx_rsqrt_nr(tq * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float gk = bf16_to_f32(norm_k[off + d]) + (zero_centered ? 1.0f : 0.0f);
        const float gq = bf16_to_f32(norm_q[off + d]) + (zero_centered ? 1.0f : 0.0f);
        dot = fmaf(k_v[i] * inv_k * gk, q_v[i] * inv_q * gq, dot);
    }
    dot = warp_sum(dot);
    if ((tid & 31) == 0) sd[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) td += sd[i];
        const float raw = td * 0.02209708691207961f; // 1 / sqrt(2048)
        gate_s = sigmoid_f32(copysignf(ptx_sqrt(fabsf(raw) + 1e-6f), raw));
    }
    __syncthreads();

    const float g_val = gate_s;
    float c_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float gv = g_val * vr_t[d];
        kg_t[d] = gv;
        c_sq = fmaf(gv, gv, c_sq);
    }
    c_sq = warp_sum(c_sq);
    if ((tid & 31) == 0) sc[tid >> 5] = c_sq;
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tc += sc[i];
        inv_c_out[t * 4 + s] = ptx_rsqrt_nr(tc * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
}

// P5b. 2D Token-Parallel Layer-1 PLE Causal 4-Tap FIR Step 2 (read-only `conv_hist4`, 0 WAR race!).
// Grid: `(32, B)` (32 * 256 = 8192 channels), Block: `256`.
extern "C" __global__ void q4_pf_ple_conv_step2(
    float* __restrict__ hc_inout,          // [B, 8192]
    const float* __restrict__ gated_in,    // [B, 8192]
    const float* __restrict__ inv_c_in,    // [B, 4]
    const uint16_t* __restrict__ norm_c,   // [8192]
    const uint16_t* __restrict__ conv_w,   // [8192, 4]
    const float* __restrict__ conv_hist4,  // [4, 8192] (read-only!)
    int start_pos,
    int zero_centered) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const int s = ch >> 11;                // ch / 2048 in 0..3
    const int step_idx = start_pos + t;
    const float ic = inv_c_in[t * 4 + s];
    const float nc = bf16_to_f32(norm_c[ch]) + (zero_centered ? 1.0f : 0.0f);

    float conv_acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int lag = 3 - tap;
        const int src_step = step_idx - lag;
        if (src_step >= 0) {
            const float hv = (t >= lag)
                ? gated_in[static_cast<size_t>(t - lag) * kQ4HcD + ch]
                : conv_hist4[static_cast<size_t>(src_step & 3) * kQ4HcD + ch];
            conv_acc = fmaf(hv * ic * nc, bf16_to_f32(conv_w[ch * 4 + tap]), conv_acc);
        }
    }
    const size_t idx = static_cast<size_t>(t) * kQ4HcD + ch;
    hc_inout[idx] += gated_in[idx] + silu_f32(conv_acc);
}

// P5c. Commit trailing `min(B, 4)` tokens into `conv_hist4` ring (`Grid: (32, 1)`, Block: `256`).
extern "C" __global__ void q4_pf_ple_conv_commit(
    const float* __restrict__ gated_in,    // [B, 8192]
    float* __restrict__ conv_hist4,        // [4, 8192]
    int start_pos,
    int B) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t_beg = (B > 4) ? (B - 4) : 0;
    for (int t = t_beg; t < B; ++t) {
        const int slot = (start_pos + t) & 3;
        conv_hist4[static_cast<size_t>(slot) * kQ4HcD + ch] = gated_in[static_cast<size_t>(t) * kQ4HcD + ch];
    }
}

// P6a. 2D Token-Parallel Batched GDN Causal Conv1d + SiLU + L2 Norm (read-only `conv_state`, 0 WAR race!).
// Grid: `(64, B)` (64 * 128 = 8192 channels x B tokens!), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_gdn_conv_norm(
    const float* __restrict__ qkv_in,      // [B, 8192]
    const uint16_t* __restrict__ conv_w,   // [8192, 4] BF16
    const float* __restrict__ conv_state,  // [4, 8192] (read-only!)
    float* __restrict__ qkv_out,           // [B, 8192] (Q, K L2-normalized; V raw SiLU)
    int start_pos,
    int B,
    const int* __restrict__ step_meta) {
    (void)B;
    const int sp = (step_meta != nullptr) ? step_meta[1] : start_pos;
    const int blk = blockIdx.x;            // 0..15=Q, 16..31=K, 32..63=V
    const int t = blockIdx.y;
    const int d = threadIdx.x;             // 0..127
    const int ch = blk * 128 + d;
    const int wb = ch * 4;

    const float c0 = (t >= 3) ? qkv_in[static_cast<size_t>(t - 3) * 8192 + ch]
                              : conv_state[((sp + t + 1) & 3) * 8192 + ch];
    const float c1 = (t >= 2) ? qkv_in[static_cast<size_t>(t - 2) * 8192 + ch]
                              : conv_state[((sp + t + 2) & 3) * 8192 + ch];
    const float c2 = (t >= 1) ? qkv_in[static_cast<size_t>(t - 1) * 8192 + ch]
                              : conv_state[((sp + t + 3) & 3) * 8192 + ch];
    const float x  = qkv_in[static_cast<size_t>(t) * 8192 + ch];

    float v = silu_f32(
        c0 * bf16_to_f32(conv_w[wb + 0]) +
        c1 * bf16_to_f32(conv_w[wb + 1]) +
        c2 * bf16_to_f32(conv_w[wb + 2]) +
        x  * bf16_to_f32(conv_w[wb + 3]));

    if (blk < 32) {
        __shared__ float s_norm[4];
        const float n2 = warp_sum(v * v);
        if ((d & 31) == 0) s_norm[d >> 5] = n2;
        __syncthreads();
        float inv = ptx_rsqrt_nr((s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3]) + 1e-6f);
        if (blk < 16) inv *= 0.08838834764831845f; // * 1/sqrt(128)
        v *= inv;
    }
    qkv_out[static_cast<size_t>(t) * 8192 + ch] = v;
}

// P6a-commit. Commit trailing 3 GDN conv history slots (`Grid: (32, 1)`, Block: `256`).
extern "C" __global__ void q4_pf_gdn_conv_commit(
    const float* __restrict__ qkv_in,      // [B, 8192]
    float* __restrict__ conv_state,        // [4, 8192]
    int start_pos,
    int B,
    const int* __restrict__ step_meta) {
    const int sp = (step_meta != nullptr) ? step_meta[1] : start_pos;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    float c0 = conv_state[((sp + 1) & 3) * 8192 + ch];
    float c1 = conv_state[((sp + 2) & 3) * 8192 + ch];
    float c2 = conv_state[((sp + 3) & 3) * 8192 + ch];
    const int t0 = (B > 3) ? (B - 3) : 0;
    for (int t = t0; t < B; ++t) {
        c0 = c1;
        c1 = c2;
        c2 = qkv_in[static_cast<size_t>(t) * 8192 + ch];
    }
    const int end_pos = sp + B;
    conv_state[((end_pos + 1) & 3) * 8192 + ch] = c0;
    conv_state[((end_pos + 2) & 3) * 8192 + ch] = c1;
    conv_state[((end_pos + 3) & 3) * 8192 + ch] = c2;
}

// P6b. Register-Resident Batched GDN Chunk Kernel (256x less GDDR7 traffic to ssm_state!).
// Grid: `(32, 2)` (32 V-heads x 2 halves of 64 rows = 64 CTAs), Block: `256` (8 warps, 8 rows/warp).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_gdn_chunk(
    const float* __restrict__ qkv_norm,    // [B, 8192]
    const float* __restrict__ a_in,        // [B, 32]
    const float* __restrict__ b_in,        // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32] BF16
    const uint16_t* __restrict__ dt_bias,  // [32] BF16
    float* __restrict__ ssm_state,         // [32, 128, 128] FP32
    float* __restrict__ raw_out,           // [B, 4096]
    int B) {
    const int hv = blockIdx.x;
    const int half = blockIdx.y;
    const int hk = hv >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base = half * 64 + warp * 8;

    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float dtb = bf16_to_f32(dt_bias[hv]);

    float* s_head = ssm_state + static_cast<size_t>(hv) * 128 * 128;
    float4 sv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sv[i] = reinterpret_cast<const float4*>(s_head + (r_base + i) * 128)[lane];
    }

    for (int t = 0; t < B; ++t) {
        const float* row_t = qkv_norm + static_cast<size_t>(t) * 8192;
        const float4 q4 = reinterpret_cast<const float4*>(row_t + hk * 128)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(row_t + 2048 + hk * 128)[lane];
        const float* v_t = row_t + 4096 + hv * 128;
        const float g_decay = ptx_exp(-al * softplus_f32(a_in[t * 32 + hv] + dtb));
        const float beta = sigmoid_f32(b_in[t * 32 + hv]);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 s = sv[i];
            s.x *= g_decay; s.y *= g_decay; s.z *= g_decay; s.w *= g_decay;
            const float pred = warp_sum(fmaf(s.x, k4.x, fmaf(s.y, k4.y, fmaf(s.z, k4.z, s.w * k4.w))));
            const float delta = (v_t[r_base + i] - pred) * beta;
            s.x = fmaf(delta, k4.x, s.x);
            s.y = fmaf(delta, k4.y, s.y);
            s.z = fmaf(delta, k4.z, s.z);
            s.w = fmaf(delta, k4.w, s.w);
            sv[i] = s;
            const float ov = warp_sum(fmaf(s.x, q4.x, fmaf(s.y, q4.y, fmaf(s.z, q4.z, s.w * q4.w))));
            if (lane == 0) raw_out[static_cast<size_t>(t) * 4096 + hv * 128 + (r_base + i)] = ov;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<float4*>(s_head + (r_base + i) * 128)[lane] = sv[i];
    }
}

__device__ __forceinline__ void q4_wy_store_a_tri(float (&a_tri)[32][65], int r, int c, float val) {
    if (r > c) {
        if (r >= 32) a_tri[r - 32][c] = val;
        else a_tri[31 - r][63 - c] = val;
    }
}

__device__ __forceinline__ float q4_wy_load_a_tri(const float (&a_tri)[32][65], int r, int c) {
    return (r >= 32) ? a_tri[r - 32][c] : a_tri[31 - r][63 - c];
}

__device__ __forceinline__ float2 q4_unpack_f16x2(uint32_t u) {
    return make_float2(f16_to_f32(u & 0xFFFFu), f16_to_f32(u >> 16));
}

// P6b-WY1. Chunkwise-64 WY Tensor Core GDN Stage A (`2` CTAs/SM inside `64 KiB` carveout, `27.5 KiB` SMEM).
// Grid: `(32, n_chunks)`, Block: `128` (`4` warps; `Q` & `K` in `qkv_norm` are ALREADY L2-normalized!).
extern "C" __global__ void __launch_bounds__(128, 2) q4_pf_gdn_wy_prep_chunk64(
    const float* __restrict__ qkv_norm,         // [B, 8192] (Q `* 1/sqrt(128)`, K unit-norm, V raw SiLU)
    const float* __restrict__ a_in,             // [B, 32]
    const float* __restrict__ b_in,             // [B, 32]
    const uint16_t* __restrict__ a_log,         // [32] BF16
    const uint16_t* __restrict__ dt_bias,       // [32] BF16
    int32_t b_count,
    uint32_t* __restrict__ wy_u_f16,            // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_w_f16,            // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_qd_f16,           // [n_chunks, 32, 64, 64] f16x2 (`[64, 128]`)
    uint32_t* __restrict__ wy_ket_f16,          // [n_chunks, 32, 128, 32] f16x2 (`K_end^T [128, 64]`)
    uint32_t* __restrict__ wy_m_f16,            // [n_chunks, 32, 64, 32] f16x2 (`M [64, 64]`)
    float* __restrict__ wy_gend_f32) {          // [n_chunks, 32] (`exp(G_{len-1})`)
    __shared__ union {
        uint32_t k[64][68];                     // 17,408 B
        float inv_t[64][65];                    // 16,640 B
        struct {
            uint32_t t16[64][36];               //  9,216 B
            uint32_t rhs_t[64][36];             //  9,216 B
        } tc_wu;
    } smem_main;
    __shared__ union {
        float a_tri[32][65];                    //  8,320 B
        uint32_t q_half[32][65];                //  8,320 B
    } smem_aux;
    __shared__ float smem_g_cum[64];
    __shared__ float smem_beta[64];

    const int vh = blockIdx.x;                  // 0..31
    const int kh = vh >> 1;                     // 0..15
    const int chunk_idx = blockIdx.y;
    const int t0 = chunk_idx * 64;
    const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
    const int tid = threadIdx.x;                // 0..127
    const int warp_id = tid >> 5;               // 0..3
    const int lane = tid & 31;
    if (len <= 0) return;

    const float al = ptx_exp(bf16_to_f32(a_log[vh]));
    const float dtb = bf16_to_f32(dt_bias[vh]);

    if (tid < 64) {
        float g = 0.0f, bt = 0.0f;
        if (tid < len) {
            const float a_raw = a_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            const float b_raw = b_in[static_cast<size_t>(t0 + tid) * 32u + vh];
            g = -al * softplus_f32(a_raw + dtb);
            bt = sigmoid_f32(b_raw);
        }
        smem_g_cum[tid] = g;
        smem_beta[tid] = bt;
    }
    __syncthreads();

    if (tid == 0) {
        float run_g = 0.0f;
        for (int t = 0; t < 64; ++t) {
            run_g += smem_g_cum[t];
            smem_g_cum[t] = run_g;
        }
        wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh] = ptx_exp(smem_g_cum[len - 1]);
    }
    __syncthreads();

    const float g_end = smem_g_cum[len - 1];
    const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
    const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

    // 1. Stage pre-normalized `K [64, 128]` into `smem_main.k`
    for (int r_base = 0; r_base < 64; r_base += 4) {
        const int r = r_base + warp_id;
        float4 kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < len) {
            const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
            kv4 = reinterpret_cast<const float4*>(row_qkv + 2048u + kh * 128)[lane];
        }
        smem_main.k[r][lane * 2 + 0] = q4_pack_f16x2(kv4.x, kv4.y);
        smem_main.k[r][lane * 2 + 1] = q4_pack_f16x2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Emit `K_end^T [128, 64]`
    if (tid < 64) {
        smem_aux.a_tri[0][tid] = (tid < len) ? ptx_exp(g_end - smem_g_cum[tid]) : 0.0f;
    }
    __syncthreads();
    {
        const int tp = lane;
        const int t_even = tp * 2;
        const int t_odd = tp * 2 + 1;
        const float exp_even = smem_aux.a_tri[0][t_even];
        const float exp_odd = smem_aux.a_tri[0][t_odd];
        #pragma unroll 4
        for (int d = warp_id; d < 128; d += 4) {
            const int pair_idx = d >> 1;
            const bool is_hi = (d & 1) != 0;
            const float2 p_even = q4_unpack_f16x2(smem_main.k[t_even][pair_idx]);
            const float2 p_odd = q4_unpack_f16x2(smem_main.k[t_odd][pair_idx]);
            const float ke0 = (t_even < len) ? ((is_hi ? p_even.y : p_even.x) * exp_even) : 0.0f;
            const float ke1 = (t_odd < len) ? ((is_hi ? p_odd.y : p_odd.x) * exp_odd) : 0.0f;
            wy_ket_f16[slot64 + static_cast<size_t>(d) * 32u + static_cast<size_t>(tp)] =
                q4_pack_f16x2(ke0, ke1);
        }
    }
    __syncthreads();

    // 3. Two-half `[32, 128]` `Q` staging + `wy_qd_f16` + Tensor Core `Q K^T -> M [64, 64]`
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    for (int half_q = 0; half_q < 2; ++half_q) {
        const int r_half_base = half_q * 32;
        for (int r_loc = warp_id; r_loc < 32; r_loc += 4) {
            const int r = r_half_base + r_loc;
            float4 qv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < len) {
                const float* row_qkv = qkv_norm + static_cast<size_t>(t0 + r) * 8192u;
                qv4 = reinterpret_cast<const float4*>(row_qkv + kh * 128)[lane];
            }
            smem_aux.q_half[r_loc][lane * 2 + 0] = q4_pack_f16x2(qv4.x, qv4.y);
            smem_aux.q_half[r_loc][lane * 2 + 1] = q4_pack_f16x2(qv4.z, qv4.w);

            const float dec = (r < len) ? ptx_exp(smem_g_cum[r]) : 0.0f;
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 0] =
                q4_pack_f16x2(qv4.x * dec, qv4.y * dec);
            wy_qd_f16[slot64 + static_cast<size_t>(r) * 64u + lane * 2 + 1] =
                q4_pack_f16x2(qv4.z * dec, qv4.w * dec);
        }
        __syncthreads();

        const int q_tile_loc = (warp_id >> 1) * 16;
        const int col_half_nt = (warp_id & 1) * 4;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
            const int nt = col_half_nt + nt_loc;
            const int r0 = r_half_base + q_tile_loc + ar;
            const int r1 = r0 + 8;
            if (r_half_base + q_tile_loc + 15 < nt * 8) {
                wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = 0u;
                wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = 0u;
                continue;
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    smem_aux.q_half[q_tile_loc + ar][k0],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0],
                    smem_aux.q_half[q_tile_loc + ar][k0 + 4],
                    smem_aux.q_half[q_tile_loc + ar + 8][k0 + 4],
                    smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
            }
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;
            const float m00 = (r0 < len && r0 >= c0) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f;
            const float m01 = (r0 < len && r0 >= c1) ? (ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f;
            const float m10 = (r1 < len && r1 >= c0) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f;
            const float m11 = (r1 < len && r1 >= c1) ? (ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f;
            wy_m_f16[slot32 + static_cast<size_t>(r0) * 32u + nt * 4 + kp_off] = q4_pack_f16x2(m00, m01);
            wy_m_f16[slot32 + static_cast<size_t>(r1) * 32u + nt * 4 + kp_off] = q4_pack_f16x2(m10, m11);
        }
        __syncthreads();
    }

    // 4. Tensor Core `K K^T` -> folded strictly lower-triangular `smem_aux.a_tri [32, 65]`
    {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (row_base + 15 <= nt * 8) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int br = nt * 8 + ar;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 8 + kp_off;
                q4_mma_m16n8k16_f16(
                    acc[0], acc[1], acc[2], acc[3],
                    smem_main.k[row_base + ar][k0],
                    smem_main.k[row_base + ar + 8][k0],
                    smem_main.k[row_base + ar][k0 + 4],
                    smem_main.k[row_base + ar + 8][k0 + 4],
                    smem_main.k[br][k0], smem_main.k[br][k0 + 4]);
            }
            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            const int c0 = nt * 8 + kp_off * 2;
            const int c1 = c0 + 1;
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c0, (r0 < len && r0 > c0) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c0]) * acc[0]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r0, c1, (r0 < len && r0 > c1) ? (smem_beta[r0] * ptx_exp(smem_g_cum[r0] - smem_g_cum[c1]) * acc[1]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c0, (r1 < len && r1 > c0) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c0]) * acc[2]) : 0.0f);
            q4_wy_store_a_tri(smem_aux.a_tri, r1, c1, (r1 < len && r1 > c1) ? (smem_beta[r1] * ptx_exp(smem_g_cum[r1] - smem_g_cum[c1]) * acc[3]) : 0.0f);
        }
    }
    __syncthreads();

    // 5a. Exact FP32 Column-Independent Inversion `T = (I + A)^{-1}` (`0` inner barriers!)
    if (tid < 64) {
        const int col = tid;
        for (int t = 0; t < 64; ++t) {
            float val = 0.0f;
            if (col < len && t < len) {
                if (t == col) val = 1.0f;
                else if (t > col) {
                    float sum = 0.0f;
                    for (int s = col; s < t; ++s) {
                        sum = fmaf(-q4_wy_load_a_tri(smem_aux.a_tri, t, s), smem_main.inv_t[s][col], sum);
                    }
                    val = sum;
                }
            }
            smem_main.inv_t[t][col] = val;
        }
    }
    __syncthreads();

    uint32_t t16_reg[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 5;
        const int cp = idx & 31;
        t16_reg[p] = q4_pack_f16x2(smem_main.inv_t[r][cp * 2], smem_main.inv_t[r][cp * 2 + 1]);
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 128 + tid;
        smem_main.tc_wu.t16[idx >> 5][idx & 31] = t16_reg[p];
    }
    __syncthreads();

    // 5b. Tensor Core `W = T * K_beta` and `U = T * V_beta` (`[64, 64] x [64, 128]`)
    auto run_tc_wu = [&](bool is_u, uint32_t* dst_f16) {
        const int row_base = warp_id * 16;
        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            const int d0_half = d_half * 64;
            const int c0_lane = lane * 2;
            #pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int tp = step * 4 + warp_id;
                const int r_even = tp * 2;
                const int r_odd = r_even + 1;
                float2 ve = make_float2(0.0f, 0.0f);
                float2 vo = make_float2(0.0f, 0.0f);
                if (r_even < len) {
                    const float* qkv_e = qkv_norm + static_cast<size_t>(t0 + r_even) * 8192u;
                    const float sc_e = is_u ? smem_beta[r_even] : (smem_beta[r_even] * ptx_exp(smem_g_cum[r_even]));
                    const float2 raw_e = *reinterpret_cast<const float2*>(
                        qkv_e + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    ve = make_float2(raw_e.x * sc_e, raw_e.y * sc_e);
                }
                if (r_odd < len) {
                    const float* qkv_o = qkv_norm + static_cast<size_t>(t0 + r_odd) * 8192u;
                    const float sc_o = is_u ? smem_beta[r_odd] : (smem_beta[r_odd] * ptx_exp(smem_g_cum[r_odd]));
                    const float2 raw_o = *reinterpret_cast<const float2*>(
                        qkv_o + (is_u ? (4096u + vh * 128) : (2048u + kh * 128)) + d0_half + c0_lane);
                    vo = make_float2(raw_o.x * sc_o, raw_o.y * sc_o);
                }
                smem_main.tc_wu.rhs_t[c0_lane + 0][tp] = q4_pack_f16x2(ve.x, vo.x);
                smem_main.tc_wu.rhs_t[c0_lane + 1][tp] = q4_pack_f16x2(ve.y, vo.y);
            }
            __syncthreads();

            const int r0 = row_base + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks > warp_id) break;
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        acc[0], acc[1], acc[2], acc[3],
                        smem_main.tc_wu.t16[r0][k0],
                        smem_main.tc_wu.t16[r1][k0],
                        smem_main.tc_wu.t16[r0][k0 + 4],
                        smem_main.tc_wu.t16[r1][k0 + 4],
                        smem_main.tc_wu.rhs_t[br][k0],
                        smem_main.tc_wu.rhs_t[br][k0 + 4]);
                }
                const int pair_out = d_half * 32 + nt * 4 + kp_off;
                dst_f16[slot64 + static_cast<size_t>(r0) * 64u + pair_out] =
                    q4_pack_f16x2((r0 < len) ? acc[0] : 0.0f, (r0 < len) ? acc[1] : 0.0f);
                dst_f16[slot64 + static_cast<size_t>(r1) * 64u + pair_out] =
                    q4_pack_f16x2((r1 < len) ? acc[2] : 0.0f, (r1 < len) ? acc[3] : 0.0f);
            }
            __syncthreads();
        }
    };
    run_tc_wu(false, wy_w_f16);
    run_tc_wu(true, wy_u_f16);
}

// P6b-WY2. Chunkwise-64 WY Tensor Core GDN Stage B: Persistent Register-State Inter-Chunk Scan.
// Grid: `(64, 1)` (`vh = blockIdx.x >> 1` in `0..31`, `dv_half = blockIdx.x & 1`), Block: `128`.
// Transposes Qwen4's `[dv, dk]` `ssm_state` layout ONCE at entry/exit (`0` inner-loop state DRAM traffic!).
extern "C" __global__ void __launch_bounds__(128, 1) q4_pf_gdn_wy_scan_chunk64(
    const uint32_t* __restrict__ wy_u_f16,
    const uint32_t* __restrict__ wy_w_f16,
    const uint32_t* __restrict__ wy_qd_f16,
    const uint32_t* __restrict__ wy_ket_f16,
    const uint32_t* __restrict__ wy_m_f16,
    const float* __restrict__ wy_gend_f32,
    int32_t b_count,
    int32_t n_chunks,
    float* __restrict__ ssm_state,              // [32, dv=128, dk=128]
    float* __restrict__ o_raw_batch) {          // [b_count, 4096]
    __shared__ union {
        uint32_t mat64x128[64][68];             // 17,408 B
        uint32_t ket[128][36];                  // 18,432 B
        uint32_t m64x64[64][36];                //  9,216 B
    } smem_a;
    __shared__ uint32_t smem_sb[4][16][68];     // 17,408 B (`35.0 KiB` total <= 48 KiB, `64 KiB` L1 intact!)

    const int vh = blockIdx.x >> 1;             // 0..31
    const int dv_half = blockIdx.x & 1;         // 0..1
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int ar = lane >> 2;
    const int kp_off = lane & 3;
    const int dv_warp_base = dv_half * 64 + warp_id * 16;

    float* S_vh = ssm_state + static_cast<size_t>(vh) * 16384u;
    float s_acc[8][2][4];
    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;            // dk0
        const int r1 = r0 + 8;                  // dk1
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2; // dv0, dv1
            s_acc[mr][nt][0] = S_vh[(c0 + 0) * 128 + r0];
            s_acc[mr][nt][1] = S_vh[(c0 + 1) * 128 + r0];
            s_acc[mr][nt][2] = S_vh[(c0 + 0) * 128 + r1];
            s_acc[mr][nt][3] = S_vh[(c0 + 1) * 128 + r1];
        }
    }

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        const int t0 = chunk_idx * 64;
        const int len = ((b_count - t0) < 64) ? (b_count - t0) : 64;
        const size_t slot64 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 4096u;
        const size_t slot32 = (static_cast<size_t>(chunk_idx) * 32u + static_cast<size_t>(vh)) * 2048u;

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, s_acc[mr][nt][3], 4);
                if ((ar & 1) == 0) {
                    const int dk_p0 = mr * 8 + (ar >> 1);
                    const int dk_p1 = dk_p0 + 4;
                    smem_sb[warp_id][col0][dk_p0] = q4_pack_f16x2(s_acc[mr][nt][0], p0);
                    smem_sb[warp_id][col1][dk_p0] = q4_pack_f16x2(s_acc[mr][nt][1], p1);
                    smem_sb[warp_id][col0][dk_p1] = q4_pack_f16x2(s_acc[mr][nt][2], p2);
                    smem_sb[warp_id][col1][dk_p1] = q4_pack_f16x2(s_acc[mr][nt][3], p3);
                }
            }
        }

        const uint4* w_src4 = reinterpret_cast<const uint4*>(wy_w_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            const uint4 v = w_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float delta_acc[4][2][4];
        const uint32_t* u_src = wy_u_f16 + slot64;
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int pair_c = (dv_warp_base >> 1) + nt * 4 + kp_off;
                const float2 u0 = q4_unpack_f16x2(u_src[r0 * 64 + pair_c]);
                const float2 u1 = q4_unpack_f16x2(u_src[r1 * 64 + pair_c]);
                float ws[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        ws[0], ws[1], ws[2], ws[3],
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
                delta_acc[tm][nt][0] = (r0 < len) ? (u0.x - ws[0]) : 0.0f;
                delta_acc[tm][nt][1] = (r0 < len) ? (u0.y - ws[1]) : 0.0f;
                delta_acc[tm][nt][2] = (r1 < len) ? (u1.x - ws[2]) : 0.0f;
                delta_acc[tm][nt][3] = (r1 < len) ? (u1.y - ws[3]) : 0.0f;
            }
        }
        __syncthreads();

        const uint4* qd_src4 = reinterpret_cast<const uint4*>(wy_qd_f16 + slot64);
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4;
            const int c4 = (i & 15) * 4;
            const uint4 v = qd_src4[i];
            smem_a.mat64x128[r][c4 + 0] = v.x;
            smem_a.mat64x128[r][c4 + 1] = v.y;
            smem_a.mat64x128[r][c4 + 2] = v.z;
            smem_a.mat64x128[r][c4 + 3] = v.w;
        }
        __syncthreads();

        float o_acc[4][2][4];
        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o_acc[tm][nt][0] = o_acc[tm][nt][1] = o_acc[tm][nt][2] = o_acc[tm][nt][3] = 0.0f;
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        o_acc[tm][nt][0], o_acc[tm][nt][1], o_acc[tm][nt][2], o_acc[tm][nt][3],
                        smem_a.mat64x128[r0][k0],
                        smem_a.mat64x128[r1][k0],
                        smem_a.mat64x128[r0][k0 + 4],
                        smem_a.mat64x128[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + kp_off * 2;
                const int col1 = col0 + 1;
                const float p0 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][0], 4);
                const float p1 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][1], 4);
                const float p2 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][2], 4);
                const float p3 = __shfl_xor_sync(0xFFFFFFFFu, delta_acc[tm][nt][3], 4);
                if ((ar & 1) == 0) {
                    const int tp0 = tm * 8 + (ar >> 1);
                    const int tp1 = tp0 + 4;
                    smem_sb[warp_id][col0][tp0] = q4_pack_f16x2(delta_acc[tm][nt][0], p0);
                    smem_sb[warp_id][col1][tp0] = q4_pack_f16x2(delta_acc[tm][nt][1], p1);
                    smem_sb[warp_id][col0][tp1] = q4_pack_f16x2(delta_acc[tm][nt][2], p2);
                    smem_sb[warp_id][col1][tp1] = q4_pack_f16x2(delta_acc[tm][nt][3], p3);
                }
            }
        }

        const uint4* m_src4 = reinterpret_cast<const uint4*>(wy_m_f16 + slot32);
        for (int i = tid; i < 64 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            const uint4 v = m_src4[i];
            smem_a.m64x64[r][c4 + 0] = v.x;
            smem_a.m64x64[r][c4 + 1] = v.y;
            smem_a.m64x64[r][c4 + 2] = v.z;
            smem_a.m64x64[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int r0 = tm * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks <= tm; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        o_acc[tm][nt][0], o_acc[tm][nt][1], o_acc[tm][nt][2], o_acc[tm][nt][3],
                        smem_a.m64x64[r0][k0],
                        smem_a.m64x64[r1][k0],
                        smem_a.m64x64[r0][k0 + 4],
                        smem_a.m64x64[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
                const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
                if (r0 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r0) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][0], o_acc[tm][nt][1]);
                }
                if (r1 < len) {
                    *reinterpret_cast<float2*>(
                        o_raw_batch + static_cast<size_t>(t0 + r1) * 4096u + vh * 128 + c0) =
                        make_float2(o_acc[tm][nt][2], o_acc[tm][nt][3]);
                }
            }
        }
        __syncthreads();

        const float g_end_exp = wy_gend_f32[static_cast<size_t>(chunk_idx) * 32u + vh];
        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[mr][nt][0] *= g_end_exp;
                s_acc[mr][nt][1] *= g_end_exp;
                s_acc[mr][nt][2] *= g_end_exp;
                s_acc[mr][nt][3] *= g_end_exp;
            }
        }

        const uint4* ket_src4 = reinterpret_cast<const uint4*>(wy_ket_f16 + slot64);
        for (int i = tid; i < 128 * 8; i += 128) {
            const int r = i >> 3;
            const int c4 = (i & 7) * 4;
            const uint4 v = ket_src4[i];
            smem_a.ket[r][c4 + 0] = v.x;
            smem_a.ket[r][c4 + 1] = v.y;
            smem_a.ket[r][c4 + 2] = v.z;
            smem_a.ket[r][c4 + 3] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 8; ++mr) {
            const int r0 = mr * 16 + ar;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int br = nt * 8 + ar;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8 + kp_off;
                    q4_mma_m16n8k16_f16(
                        s_acc[mr][nt][0], s_acc[mr][nt][1], s_acc[mr][nt][2], s_acc[mr][nt][3],
                        smem_a.ket[r0][k0],
                        smem_a.ket[r1][k0],
                        smem_a.ket[r0][k0 + 4],
                        smem_a.ket[r1][k0 + 4],
                        smem_sb[warp_id][br][k0],
                        smem_sb[warp_id][br][k0 + 4]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 8; ++mr) {
        const int r0 = mr * 16 + ar;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = dv_warp_base + nt * 8 + kp_off * 2;
            S_vh[(c0 + 0) * 128 + r0] = s_acc[mr][nt][0];
            S_vh[(c0 + 1) * 128 + r0] = s_acc[mr][nt][1];
            S_vh[(c0 + 0) * 128 + r1] = s_acc[mr][nt][2];
            S_vh[(c0 + 1) * 128 + r1] = s_acc[mr][nt][3];
        }
    }
}

// P6c. Batched GDN Output RMSNorm * sigmoid(z). Grid: `(32, B)`, Block: `128`.
extern "C" __global__ void q4_pf_gdn_out_norm(
    const float* __restrict__ raw_out,     // [B, 4096]
    const float* __restrict__ z_in,        // [B, 4096]
    const uint16_t* __restrict__ norm_w,   // [128] BF16
    float* __restrict__ out_4096) {        // [B, 4096]
    const int hv = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t idx = static_cast<size_t>(t) * 4096 + hv * 128 + d;
    const float o_val = raw_out[idx];
    float o2 = warp_sum(o_val * o_val);
    __shared__ float s_onorm[4];
    if ((d & 31) == 0) s_onorm[d >> 5] = o2;
    __syncthreads();
    const float o_inv = ptx_rsqrt_nr((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
    out_4096[idx] = (o_val * o_inv * bf16_to_f32(norm_w[d])) * sigmoid_f32(z_in[idx]);
}

// P7. Batched QSA Q/K RMSNorm + Partial RoPE + KV Cache Write. Grid: `(18, B)`, Block: `256`.
extern "C" __global__ void q4_pf_qsa_norm_rope_kv_write(
    const float* __restrict__ q_proj,      // [B, 8192]
    const float* __restrict__ k_proj,      // [B, 512]
    const float* __restrict__ v_proj,      // [B, 512]
    const uint16_t* __restrict__ q_norm_w, // [256]
    const uint16_t* __restrict__ k_norm_w, // [256]
    const float* __restrict__ inv_freq32,  // [32]
    float* __restrict__ q_out,             // [B, 4096]
    float* __restrict__ q_gate,            // [B, 4096]
    void* __restrict__ k_cache,            // [cap, 2, 256]
    void* __restrict__ v_cache,            // [cap, 2, 256]
    uint16_t* __restrict__ k_scales,       // [cap, 2] or nullptr
    uint16_t* __restrict__ v_scales,       // [cap, 2] or nullptr
    int start_pos,
    int kv_int8,
    int zero_centered) {
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;
    const int d = threadIdx.x;
    __shared__ float s_buf[256], s_red[8];

    if (blk < kQ4QsaNQ) {
        const float* qp = q_proj + static_cast<size_t>(t) * 8192;
        const float qv = qp[blk * 512 + d];
        const float gv = qp[blk * 512 + 256 + d];
        q_gate[static_cast<size_t>(t) * 4096 + blk * 256 + d] = sigmoid_f32(gv);
        float q2 = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = q2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(q_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = qv * inv * gw;
        __syncthreads();
        float out = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            ptx_sincos_reduced(ang, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[static_cast<size_t>(t) * 4096 + blk * 256 + d] = out;
    } else {
        const int hkv = blk - kQ4QsaNQ;
        const float kv = k_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
        const float vv = v_proj[static_cast<size_t>(t) * 512 + hkv * 256 + d];
        float k2 = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = k2;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        const float inv = ptx_rsqrt_nr(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(k_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = kv * inv * gw;
        __syncthreads();
        float k_rot = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            ptx_sincos_reduced(ang, &s, &c);
            const float x0 = s_buf[pair], x1 = s_buf[pair + 32];
            k_rot = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        const size_t dst_off = (static_cast<size_t>(pos) * kQ4QsaNKV + hkv) * 256 + d;
        if (!kv_int8) {
            reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_rot);
            reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(vv);
        } else {
            float km = warp_max(fabsf(k_rot));
            float vm = warp_max(fabsf(vv));
            __shared__ float skm[8], svm[8];
            if ((d & 31) == 0) { skm[d >> 5] = km; svm[d >> 5] = vm; }
            __syncthreads();
            float kmax = 1e-6f, vmax = 1e-6f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { kmax = fmaxf(kmax, skm[i]); vmax = fmaxf(vmax, svm[i]); }
            const float ks = kmax * (1.0f / 127.0f), vs = vmax * (1.0f / 127.0f);
            const float inv_ks = 127.0f * ptx_rcp_nr(kmax);
            const float inv_vs = 127.0f * ptx_rcp_nr(vmax);
            if (d == 0) {
                k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
            }
            const int lane = d & 31;
            const uint32_t kb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot * inv_ks, -127.0f), 127.0f))));
            const uint32_t vb0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv * inv_vs, -127.0f), 127.0f))));
            const uint32_t kb1 = __shfl_down_sync(0xffffffffu, kb0, 1);
            const uint32_t kb2 = __shfl_down_sync(0xffffffffu, kb0, 2);
            const uint32_t kb3 = __shfl_down_sync(0xffffffffu, kb0, 3);
            const uint32_t vb1 = __shfl_down_sync(0xffffffffu, vb0, 1);
            const uint32_t vb2 = __shfl_down_sync(0xffffffffu, vb0, 2);
            const uint32_t vb3 = __shfl_down_sync(0xffffffffu, vb0, 3);
            if ((lane & 3) == 0) {
                reinterpret_cast<uint32_t*>(k_cache)[dst_off >> 2] = kb0 | (kb1 << 8) | (kb2 << 16) | (kb3 << 24);
                reinterpret_cast<uint32_t*>(v_cache)[dst_off >> 2] = vb0 | (vb1 << 8) | (vb2 << 16) | (vb3 << 24);
            }
        }
    }
}

// P8. 2-CTAs/SM Register-Q 4-Query x 8-Head (`BM=32, BN=32`) Blackwell FP16 Tensor Core GQA FlashAttention
// (`mma.m16n8k16`, Dense + Sparse QSA Top-512, `30,292 B = 29.58 KiB <= 31 KiB` SMEM -> `2 CTAs/SM` = `16 warps/SM`
// inside `64 KiB` carveout, preserving the full `64 KiB` L1 cache!).
// - Holds pre-scaled `Q * 0.0625f` in `q_reg[16][4]` registers (`0 B` sQ SMEM, `0` inner-loop sQ `LDS`!).
// - Partitions `BN = 32` KV columns across `dw = 0..3` (`8` cols/warp -> `0 B` `s_qk` partial-sum SMEM!).
// - 256-thread parallel bitmask union for `Top-512` sparse blocks (`<= 128K` tokens, 4-way merge fallback `> 128K`).
// Grid: `(2, ceil(B / 4))`, Block: `256` (8 warps: `qp = warp >> 2` in `0..1`, `dw = warp & 3` in `0..3`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_flash_attn(
    const float* __restrict__ q_in,              // [B, 4096]
    const float* __restrict__ q_gate,            // [B, 4096]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,                     // [B, 4096]
    int start_pos,
    int B,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks_batch) { // nullptr or [B, 512]
    const int hkv = blockIdx.x;                  // 0..1
    const int q_base = blockIdx.y * 4;           // 4 query tokens per CTA!
    const int tid = threadIdx.x;                 // 0..255
    const int warp = tid >> 5;                   // 0..7
    const int lane = tid & 31;
    const int qp = warp >> 2;                    // 0..1 (`q0,q1` vs `q2,q3`)
    const int dw = warp & 3;                     // 0..3 (`8` KV-cols in QK^T, `64` D-cols in PV)
    const int gid = lane >> 2;                   // 0..7 (`Q` head local index!)
    const int tid4 = lane & 3;                   // 0..3

    __shared__ union {
        uint32_t sK[32][132];                    // 16,896 B
        uint32_t sVt[256][18];                   // 18,432 B
        uint32_t s_bmask[4][1024];               // 16,384 B (parallel sparse union up to 128K tokens!)
    } skv;
    __shared__ uint32_t sP[2][16][18];           //  2,304 B
    __shared__ float s_wmax[2][4][16];           //    512 B
    __shared__ float s_wsum[2][4][16];           //    512 B
    __shared__ uint32_t s_ublk[2052];            //  8,208 B (`(blk_id << 4) | mask4`)
    __shared__ int s_kv_tok[32];                 //    128 B
    __shared__ uint32_t s_kv_msk[32];            //    128 B
    __shared__ int s_wcnt[8];                    //     32 B
    __shared__ int s_nq[4], s_nbq[4];            //     32 B
    __shared__ int s_u_cnt;                      //      4 B -> Total = 30,292 B (`29.58 KiB` -> 2 CTAs/SM!)

    if (tid < 4) {
        const int nq = (q_base + tid < B) ? (start_pos + q_base + tid + 1) : 0;
        s_nq[tid] = nq;
        s_nbq[tid] = nq >> 2;
    }
    __syncthreads();

    const int max_seq = max(max(s_nq[0], s_nq[1]), max(s_nq[2], s_nq[3]));
    const int max_nb = (max_seq + 3) >> 2;
    const bool any_sparse = (sel_blocks_batch != nullptr)
        && ((s_nbq[0] > 512) || (s_nbq[1] > 512) || (s_nbq[2] > 512) || (s_nbq[3] > 512));

    if (any_sparse) {
        if (max_nb <= 32768) {
            const int words_needed = (max_nb + 31) >> 5;
            for (int w = tid; w < words_needed; w += 256) {
                skv.s_bmask[0][w] = 0u;
                skv.s_bmask[1][w] = 0u;
                skv.s_bmask[2][w] = 0u;
                skv.s_bmask[3][w] = 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                const int nq = s_nq[qs];
                const int nb = s_nbq[qs];
                if (nq <= 0) continue;
                if (nb <= 512) {
                    for (int w = tid; w < words_needed; w += 256) {
                        const int b_lo = w * 32;
                        uint32_t mw = 0u;
                        if (b_lo + 32 <= nb) mw = 0xFFFFFFFFu;
                        else if (b_lo < nb) mw = (1u << (nb - b_lo)) - 1u;
                        if ((nq & 3) != 0 && (nb >> 5) == w) mw |= (1u << (nb & 31));
                        skv.s_bmask[qs][w] = mw;
                    }
                } else {
                    const int32_t* sb = sel_blocks_batch + static_cast<size_t>(q_base + qs) * 512u;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int b_id = sb[p * 256 + tid];
                        if (b_id >= 0 && b_id < nb) {
                            atomicOr(&skv.s_bmask[qs][b_id >> 5], 1u << (b_id & 31));
                        }
                    }
                    if (tid == 0 && (nq & 3) != 0) {
                        atomicOr(&skv.s_bmask[qs][nb >> 5], 1u << (nb & 31));
                    }
                }
            }
            __syncthreads();

            int u_cur = 0;
            for (int base_w = 0; base_w < words_needed; base_w += 256) {
                const int w = base_w + tid;
                const uint32_t m0 = (w < words_needed) ? skv.s_bmask[0][w] : 0u;
                const uint32_t m1 = (w < words_needed) ? skv.s_bmask[1][w] : 0u;
                const uint32_t m2 = (w < words_needed) ? skv.s_bmask[2][w] : 0u;
                const uint32_t m3 = (w < words_needed) ? skv.s_bmask[3][w] : 0u;
                uint32_t uw = m0 | m1 | m2 | m3;
                const int my_cnt = __popc(uw);
                int pref = my_cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                    if (lane >= off) pref += v;
                }
                if (lane == 31) s_wcnt[warp] = pref;
                __syncthreads();
                if (warp == 0) {
                    int wc = (lane < 8) ? s_wcnt[lane] : 0;
                    #pragma unroll
                    for (int off = 1; off < 8; off <<= 1) {
                        const int v = __shfl_up_sync(0xFFFFFFFFu, wc, off);
                        if (lane >= off) wc += v;
                    }
                    if (lane < 8) s_wcnt[lane] = wc;
                }
                __syncthreads();
                int out_idx = u_cur + ((warp > 0) ? s_wcnt[warp - 1] : 0) + pref - my_cnt;
                while (uw != 0u) {
                    const int bit = __ffs(uw) - 1;
                    uw &= (uw - 1u);
                    const uint32_t msk4 = (((m0 >> bit) & 1u) << 0)
                                        | (((m1 >> bit) & 1u) << 1)
                                        | (((m2 >> bit) & 1u) << 2)
                                        | (((m3 >> bit) & 1u) << 3);
                    s_ublk[out_idx++] = (static_cast<uint32_t>(w * 32 + bit) << 4) | msk4;
                }
                u_cur += s_wcnt[7];
                __syncthreads();
            }
            if (tid == 0) s_u_cnt = u_cur;
            __syncthreads();
        } else {
            if (tid == 0) {
                int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                const int n0s = s_nq[0], n1s = s_nq[1], n2s = s_nq[2], n3s = s_nq[3];
                const int ls0 = (n0s <= 0) ? 0 : (((s_nbq[0] > 512) ? 512 : s_nbq[0]) + (((n0s & 3) != 0) ? 1 : 0));
                const int ls1 = (n1s <= 0) ? 0 : (((s_nbq[1] > 512) ? 512 : s_nbq[1]) + (((n1s & 3) != 0) ? 1 : 0));
                const int ls2 = (n2s <= 0) ? 0 : (((s_nbq[2] > 512) ? 512 : s_nbq[2]) + (((n2s & 3) != 0) ? 1 : 0));
                const int ls3 = (n3s <= 0) ? 0 : (((s_nbq[3] > 512) ? 512 : s_nbq[3]) + (((n3s & 3) != 0) ? 1 : 0));
                auto peek_blk = [&](int qs, int p, int lsq) -> int {
                    if (p >= lsq) return 0x7fffffff;
                    const int nb = s_nbq[qs];
                    const int main_len = (nb > 512) ? 512 : nb;
                    if (p == main_len) return nb;
                    return (nb > 512) ? sel_blocks_batch[static_cast<size_t>(q_base + qs) * 512u + p] : p;
                };
                int u = 0;
                while (true) {
                    const int b0 = peek_blk(0, i0, ls0);
                    const int b1 = peek_blk(1, i1, ls1);
                    const int b2 = peek_blk(2, i2, ls2);
                    const int b3 = peek_blk(3, i3, ls3);
                    const int mn = min(min(b0, b1), min(b2, b3));
                    if (mn == 0x7fffffff) break;
                    uint32_t msk4 = 0u;
                    if (b0 == mn) { msk4 |= 1u; ++i0; if (peek_blk(0, i0, ls0) == mn) ++i0; }
                    if (b1 == mn) { msk4 |= 2u; ++i1; if (peek_blk(1, i1, ls1) == mn) ++i1; }
                    if (b2 == mn) { msk4 |= 4u; ++i2; if (peek_blk(2, i2, ls2) == mn) ++i2; }
                    if (b3 == mn) { msk4 |= 8u; ++i3; if (peek_blk(3, i3, ls3) == mn) ++i3; }
                    s_ublk[u++] = (static_cast<uint32_t>(mn) << 4) | msk4;
                }
                s_u_cnt = u;
            }
            __syncthreads();
        }
    }

    // Load pre-scaled `Q * 0.0625f` (`1 / sqrt(256)`) directly into `q_reg[16][4]` AFTER sparse setup!
    const int qt0 = q_base + qp * 2;
    const int qt1 = qt0 + 1;
    const int hq = hkv * 8 + gid;
    uint32_t q_reg[16][4];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int d_lo = ks * 16 + tid4 * 2;
        const int d_hi = d_lo + 8;
        if (qt0 < B) {
            const float* qp0 = q_in + static_cast<size_t>(qt0) * 4096u + hq * 256;
            const float2 f0 = *reinterpret_cast<const float2*>(qp0 + d_lo);
            const float2 f2 = *reinterpret_cast<const float2*>(qp0 + d_hi);
            q_reg[ks][0] = q4_pack_f16x2(f0.x * 0.0625f, f0.y * 0.0625f);
            q_reg[ks][2] = q4_pack_f16x2(f2.x * 0.0625f, f2.y * 0.0625f);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (qt1 < B) {
            const float* qp1 = q_in + static_cast<size_t>(qt1) * 4096u + hq * 256;
            const float2 f1 = *reinterpret_cast<const float2*>(qp1 + d_lo);
            const float2 f3 = *reinterpret_cast<const float2*>(qp1 + d_hi);
            q_reg[ks][1] = q4_pack_f16x2(f1.x * 0.0625f, f1.y * 0.0625f);
            q_reg[ks][3] = q4_pack_f16x2(f3.x * 0.0625f, f3.y * 0.0625f);
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    float o_acc[8][4];
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        o_acc[id][0] = o_acc[id][1] = o_acc[id][2] = o_acc[id][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const int jp = tid >> 4;                     // 0..15 (`16` key-pairs = `32` KV tokens in parallel!)
    const int d_lane = tid & 15;                 // 0..15
    const int n_tiles = any_sparse ? ((s_u_cnt + 7) >> 3) : ((max_seq + 31) >> 5);
    for (int tile = 0; tile < n_tiles; ++tile) {
        if (tid < 32) {
            const int j = tid;
            const int n0s = s_nq[0], n1s = s_nq[1], n2s = s_nq[2], n3s = s_nq[3];
            if (!any_sparse) {
                const int t = tile * 32 + j;
                s_kv_tok[j] = t;
                s_kv_msk[j] = ((t < n0s) ? 1u : 0u) | ((t < n1s) ? 2u : 0u)
                            | ((t < n2s) ? 4u : 0u) | ((t < n3s) ? 8u : 0u);
            } else {
                const int ui = tile * 8 + (j >> 2);
                if (ui < s_u_cnt) {
                    const uint32_t pk = s_ublk[ui];
                    const int t = static_cast<int>(pk >> 4) * 4 + (j & 3);
                    const uint32_t bm = pk & 0xFu;
                    s_kv_tok[j] = t;
                    s_kv_msk[j] = (((bm & 1u) != 0u && t < n0s) ? 1u : 0u)
                                | (((bm & 2u) != 0u && t < n1s) ? 2u : 0u)
                                | (((bm & 4u) != 0u && t < n2s) ? 4u : 0u)
                                | (((bm & 8u) != 0u && t < n3s) ? 8u : 0u);
                } else {
                    s_kv_tok[j] = 0;
                    s_kv_msk[j] = 0u;
                }
            }
        }
        __syncthreads();

        // 1. 128-bit coalesced load of 32 KV keys (`32` keys x `32` `uint4` = `1024` `uint4` across `256` threads = `4` `uint4`/thread!)
        if (!kv_int8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = warp + s * 8;      // 0..31 (1 warp = 32 lanes = 32 uint4 = 256 FP16s!)
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                if (s_kv_msk[j] != 0u) {
                    const size_t hs = static_cast<size_t>(s_kv_tok[j]) * kQ4QsaNKV + hkv;
                    kv4 = reinterpret_cast<const uint4*>(k_cache)[hs * 32u + lane];
                }
                skv.sK[j][lane * 4 + 0] = kv4.x;
                skv.sK[j][lane * 4 + 1] = kv4.y;
                skv.sK[j][lane * 4 + 2] = kv4.z;
                skv.sK[j][lane * 4 + 3] = kv4.w;
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
                const int idx = tid + s * 256;   // 0..4095
                const int j = idx >> 7;          // 0..31
                const int c2 = idx & 127;        // 0..127
                uint32_t kv = 0u;
                if (s_kv_msk[j] != 0u) {
                    const int t = s_kv_tok[j];
                    const size_t base_off = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 256u;
                    const float ks = f16_to_f32(k_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
                    const uint32_t kw = reinterpret_cast<const uint32_t*>(k_cache)[(base_off >> 2) + (c2 >> 1)];
                    const int sh = (c2 & 1) * 16;
                    kv = q4_pack_f16x2(
                        static_cast<float>(static_cast<int8_t>((kw >> sh) & 0xFFu)) * ks,
                        static_cast<float>(static_cast<int8_t>((kw >> (sh + 8)) & 0xFFu)) * ks);
                }
                skv.sK[j][c2] = kv;
            }
        }
        __syncthreads();

        // 2. Tensor Core Q @ K^T (`dw` owns KV cols `dw*8 .. dw*8+7` over full `D = 256` -> 0 `s_qk` SMEM!)
        float sp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int br_k = dw * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int ko = ks * 8 + tid4;
            q4_mma_m16n8k16_f16(
                sp[0], sp[1], sp[2], sp[3],
                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                skv.sK[br_k][ko], skv.sK[br_k][ko + 4]);
        }
        const uint32_t m_c0 = s_kv_msk[dw * 8 + tid4 * 2 + 0];
        const uint32_t m_c1 = s_kv_msk[dw * 8 + tid4 * 2 + 1];
        const uint32_t qbit0 = 1u << (qp * 2);
        const uint32_t qbit1 = qbit0 << 1;
        sp[0] = ((m_c0 & qbit0) != 0u) ? sp[0] : -1e30f;
        sp[1] = ((m_c1 & qbit0) != 0u) ? sp[1] : -1e30f;
        sp[2] = ((m_c0 & qbit1) != 0u) ? sp[2] : -1e30f;
        sp[3] = ((m_c1 & qbit1) != 0u) ? sp[3] : -1e30f;

        float rm0 = fmaxf(sp[0], sp[1]);
        float rm1 = fmaxf(sp[2], sp[3]);
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        if (tid4 == 0) {
            s_wmax[qp][dw][gid] = rm0;
            s_wmax[qp][dw][gid + 8] = rm1;
        }
        __syncthreads();

        // 3. Online Softmax + Overlapped Load/Transpose of 32 KV Values into `skv.sVt[256][18]`!
        const float tm0 = fmaxf(fmaxf(s_wmax[qp][0][gid], s_wmax[qp][1][gid]),
                                fmaxf(s_wmax[qp][2][gid], s_wmax[qp][3][gid]));
        const float tm1 = fmaxf(fmaxf(s_wmax[qp][0][gid + 8], s_wmax[qp][1][gid + 8]),
                                fmaxf(s_wmax[qp][2][gid + 8], s_wmax[qp][3][gid + 8]));
        const float mn0 = fmaxf(m0, tm0);
        const float mn1 = fmaxf(m1, tm1);
        const float eo0 = (m0 <= -1e29f) ? 0.0f : ptx_exp(m0 - mn0);
        const float eo1 = (m1 <= -1e29f) ? 0.0f : ptx_exp(m1 - mn1);
        #pragma unroll
        for (int id = 0; id < 8; ++id) {
            o_acc[id][0] *= eo0;
            o_acc[id][1] *= eo0;
            o_acc[id][2] *= eo1;
            o_acc[id][3] *= eo1;
        }

        const float p0 = (sp[0] <= -1e29f) ? 0.0f : ptx_exp(sp[0] - mn0);
        const float p1 = (sp[1] <= -1e29f) ? 0.0f : ptx_exp(sp[1] - mn0);
        const float p2 = (sp[2] <= -1e29f) ? 0.0f : ptx_exp(sp[2] - mn1);
        const float p3 = (sp[3] <= -1e29f) ? 0.0f : ptx_exp(sp[3] - mn1);
        sP[qp][gid][dw * 4 + tid4]     = q4_pack_f16x2(p0, p1);
        sP[qp][gid + 8][dw * 4 + tid4] = q4_pack_f16x2(p2, p3);

        float rsum0 = p0 + p1;
        float rsum1 = p2 + p3;
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        if (tid4 == 0) {
            s_wsum[qp][dw][gid] = rsum0;
            s_wsum[qp][dw][gid + 8] = rsum1;
        }

        // Load & 2x2-transpose 32 KV values (`jp = 0..15`, `d_lane = 0..15`) BEFORE barrier!
        {
            const int j0 = jp * 2;
            const int j1 = j0 + 1;
            const bool v0_ok = (s_kv_msk[j0] != 0u);
            const bool v1_ok = (s_kv_msk[j1] != 0u);
            const int vt0 = s_kv_tok[j0];
            const int vt1 = s_kv_tok[j1];
            const float vs0 = (kv_int8 && v0_ok)
                ? f16_to_f32(v_scales[static_cast<size_t>(vt0) * kQ4QsaNKV + hkv]) : 0.0f;
            const float vs1 = (kv_int8 && v1_ok)
                ? f16_to_f32(v_scales[static_cast<size_t>(vt1) * kQ4QsaNKV + hkv]) : 0.0f;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int d0 = db * 32 + d_lane * 2;
                uint32_t vj0 = 0u, vj1 = 0u;
                if (v0_ok) {
                    const size_t base0 = (static_cast<size_t>(vt0) * kQ4QsaNKV + hkv) * 256u;
                    if (!kv_int8) {
                        vj0 = reinterpret_cast<const uint32_t*>(v_cache)[(base0 + d0) >> 1];
                    } else {
                        const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[(base0 + d0) >> 2];
                        const int sh = ((d0 >> 1) & 1) * 16;
                        vj0 = q4_pack_f16x2(
                            static_cast<float>(static_cast<int8_t>((vw >> sh) & 0xFFu)) * vs0,
                            static_cast<float>(static_cast<int8_t>((vw >> (sh + 8)) & 0xFFu)) * vs0);
                    }
                }
                if (v1_ok) {
                    const size_t base1 = (static_cast<size_t>(vt1) * kQ4QsaNKV + hkv) * 256u;
                    if (!kv_int8) {
                        vj1 = reinterpret_cast<const uint32_t*>(v_cache)[(base1 + d0) >> 1];
                    } else {
                        const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[(base1 + d0) >> 2];
                        const int sh = ((d0 >> 1) & 1) * 16;
                        vj1 = q4_pack_f16x2(
                            static_cast<float>(static_cast<int8_t>((vw >> sh) & 0xFFu)) * vs1,
                            static_cast<float>(static_cast<int8_t>((vw >> (sh + 8)) & 0xFFu)) * vs1);
                    }
                }
                skv.sVt[d0][jp]     = (vj0 & 0xFFFFu) | (vj1 << 16);
                skv.sVt[d0 + 1][jp] = (vj0 >> 16) | (vj1 & 0xFFFF0000u);
            }
        }
        __syncthreads();

        const float bl0 = (s_wsum[qp][0][gid] + s_wsum[qp][1][gid]) + (s_wsum[qp][2][gid] + s_wsum[qp][3][gid]);
        const float bl1 = (s_wsum[qp][0][gid + 8] + s_wsum[qp][1][gid + 8]) + (s_wsum[qp][2][gid + 8] + s_wsum[qp][3][gid + 8]);
        l0 = fmaf(l0, eo0, bl0);
        l1 = fmaf(l1, eo1, bl1);
        m0 = mn0;
        m1 = mn1;

        // 4. Tensor Core O += P @ V (`ks = 0..1` over 32 KV tokens, `id = 0..7` over `dw*64 .. dw*64+63`)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kp0 = ks * 8 + tid4;
            const uint32_t pr0 = sP[qp][gid][kp0];
            const uint32_t pr1 = sP[qp][gid + 8][kp0];
            const uint32_t pr2 = sP[qp][gid][kp0 + 4];
            const uint32_t pr3 = sP[qp][gid + 8][kp0 + 4];
            #pragma unroll
            for (int id = 0; id < 8; ++id) {
                const int rn = dw * 64 + id * 8 + gid;
                q4_mma_m16n8k16_f16(
                    o_acc[id][0], o_acc[id][1], o_acc[id][2], o_acc[id][3],
                    pr0, pr1, pr2, pr3,
                    skv.sVt[rn][kp0], skv.sVt[rn][kp0 + 4]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp_nr(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp_nr(l1) : 0.0f;
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        const int d0 = dw * 64 + id * 8 + tid4 * 2;
        if (qt0 < B) {
            const size_t off0 = static_cast<size_t>(qt0) * 4096u + hq * 256 + d0;
            const float2 g0 = *reinterpret_cast<const float2*>(q_gate + off0);
            *reinterpret_cast<float2*>(out + off0) =
                make_float2((o_acc[id][0] * inv_l0) * g0.x, (o_acc[id][1] * inv_l0) * g0.y);
        }
        if (qt1 < B) {
            const size_t off1 = static_cast<size_t>(qt1) * 4096u + hq * 256 + d0;
            const float2 g1 = *reinterpret_cast<const float2*>(q_gate + off1);
            *reinterpret_cast<float2*>(out + off1) =
                make_float2((o_acc[id][2] * inv_l1) * g1.x, (o_acc[id][3] * inv_l1) * g1.y);
        }
    }
}

// P9. Batched 256-Expert Top-8 Router. Grid: `(B, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_router_top8(
    const float* __restrict__ logits,      // [B, 256]
    int* __restrict__ top8_ids,            // [B, 8]
    float* __restrict__ top8_weights) {    // [B, 8]
    const int t = blockIdx.x;
    const int e = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;
    const float v = logits[static_cast<size_t>(t) * 256 + e];

    __shared__ float s_wm[8], s_ws[8], s_bv[8], s_topw[kQ4TopK];
    __shared__ int s_bi[8];

    float wm = warp_max(v);
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    float mx = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_wm[i]);

    float p = ptx_exp(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    p *= ptx_rcp_nr(sum);

    bool picked = false;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        float cv = picked ? -1.0f : p;
        int ci = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; }
        }
        if (lane == 0) { s_bv[warp] = cv; s_bi[warp] = ci; }
        __syncthreads();
        float bv = s_bv[0];
        int bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        if (e == bi) picked = true;
        if (e == 0) {
            top8_ids[t * kQ4TopK + k] = bi;
            s_topw[k] = bv;
        }
        __syncthreads();
    }
    if (e < kQ4TopK) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < kQ4TopK; ++k) wsum += s_topw[k];
        const float inv = (wsum > 0.0f) ? ptx_rcp_nr(wsum) : 1.0f;
        top8_weights[t * kQ4TopK + e] = s_topw[e] * inv;
    }
}

// P10. Batched Shared SwiGLU (`[B, 512]`). Grid: `(2, B)`, Block: `256`.
extern "C" __global__ void q4_pf_shared_swiglu(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const size_t idx = static_cast<size_t>(t) * kQ4MoeFf + d;
    out[idx] = silu_f32(g[idx]) * u[idx];
}

// P11. Initialize `pf_branch[B, 2048] = sigmoid(sh_gate[t]) * sh_out[t, d]`. Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void q4_pf_branch_init_shared(
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate,
    float* __restrict__ branch_out) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const float sg = sigmoid_f32(sh_gate[t]);
    const size_t idx = static_cast<size_t>(t) * kQ4D + d;
    branch_out[idx] = sg * sh_out[idx];
}

// P12.0. On-device 0-sync MoE Expert Histogram + Exclusive Prefix Sum + Load-Balanced Non-Empty Tile Queue!
// Emits:
//   - `exp_offsets[0..256]`: exclusive prefix sums (`exp_offsets[256] = total_pairs`)
//   - `exp_offsets[257]`: `total_tiles = sum_{e=0..255} ceil(cnt_e / 64)`
//   - `exp_offsets[258 .. 258 + total_tiles]`: `(exp << 16) | mt` for every non-empty 64-token tile!
// Grid: `(1, 1)`, Block: `256` (1 thread per expert `e in 0..255`). Eliminates hot-expert straggler tails!
extern "C" __global__ void q4_pf_moe_group_sort(
    const int* __restrict__ top8_ids,      // [B * 8]
    int* __restrict__ exp_offsets,         // [258 + max_tiles]
    int* __restrict__ exp_tok_idx,         // [B * 8]
    int* __restrict__ exp_slot_idx,        // [B * 8]
    int total_pairs) {                     // B * 8
    const int tid = threadIdx.x;
    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_warp_tot[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 1. Exclusive prefix sum over 256 counts (8 warps x 32 lanes)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int val = s_cnt[tid];
    int scan = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int excl = warp_base + scan - val;
    exp_offsets[tid] = excl;
    s_off[tid] = excl;
    if (tid == 255) exp_offsets[256] = warp_base + scan;
    __syncthreads();

    // 2. Build contiguous non-empty 64-token `(exp, mt)` tile work-queue!
    const int nt = (val + 63) >> 6;
    int tscan = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, tscan, off);
        if (lane >= off) tscan += up;
    }
    if (lane == 31) s_warp_tot[warp] = tscan;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int tw_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int texcl = tw_base + tscan - nt;
    if (tid == 255) exp_offsets[257] = tw_base + tscan;
    for (int mt = 0; mt < nt; ++mt) {
        exp_offsets[258 + texcl + mt] = (tid << 16) | mt;
    }

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) {
            const int pos = atomicAdd(&s_off[e], 1);
            exp_tok_idx[pos] = i >> 3;
            exp_slot_idx[pos] = i & 7;
        }
    }
}

// P12.0b. Per-row Block-128 FP8 E4M3 Activation Quantizer (`[M, cols] -> x_fp8 [M, cols], x_sc [M, cols/128]`).
// Grid: `(cols / 128, M)`, Block: `32` (1 warp per 128-float block).
extern "C" __global__ void q4_pf_quant_act_fp8_blk128(
    const float* __restrict__ x_f32,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_sc,
    int cols) {
    const int cb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_cb = cols >> 7;
    const float4 xv = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(m) * cols + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_sc[static_cast<size_t>(m) * n_cb + cb] = sc;
    reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * cols + cb * 128)[lane] =
        q4_pack_e4m3x4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
}

// P12a. Blackwell Native `mxf8f6f4` FP8 Tensor Core Grouped MoE Up+Gate+SwiGLU
// (`BM=64, BN=64, BK=64`, Contiguous-Slice Non-Empty Tile Queue -> zero empty CTAs & zero hot-expert tail!).
// Grid: `(8, tile_slots)`, Block: `256` (`15.75 KiB` SMEM -> `2+ CTAs/SM`, `64 KiB` L1 intact!).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_fp8_up_grouped(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const uint8_t* __restrict__ x_fp8,     // [B, 2048] E4M3
    const float* __restrict__ x_sc,        // [B, 16] F32
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int n_blk = bn >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48 (4 M-warps = BM=64!)
    const int wn = (warp & 1) * 32;        // 0, 32 (2 N-warps = BN=64!)
    const int gid = lane >> 2;             // 0..7
    const int tid4 = lane & 3;             // 0..3

    __shared__ uint32_t sA[64][20];        // 64 rows x 64 e4m3 (16 u32 + 4 pad = 5,120 B)
    __shared__ uint32_t sBg[64][20];       // 64 rows x 64 e4m3 (5,120 B)
    __shared__ uint32_t sBu[64][20];       // 64 rows x 64 e4m3 (5,120 B)
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];

    const int a_r = tid >> 2;              // 0..63
    const int a_c4 = tid & 3;              // 0..3 (16 B = 4 u32)
    const int gr = bn + a_r;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const uint8_t* exp_fp8 = gate_up_fp8 + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
        const float* exp_sc = gate_up_sc + static_cast<size_t>(exp) * 8u * 16u;

        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float acc_u[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        const int my_tok = s_tok[a_r];
        const bool a_valid = (a_r < cnt);

        for (int cb = 0; cb < 16; ++cb) {
            if (tid < 64) {
                s_xsc[tid] = (tid < cnt) ? x_sc[static_cast<size_t>(s_tok[tid]) * 16 + cb] : 0.0f;
            }
            float bg[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            float bu[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                const int k0 = cb * 128 + kb * 64;
                uint4 av = {0u, 0u, 0u, 0u};
                if (a_valid) {
                    av = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(my_tok) * kQ4D + k0 + a_c4 * 16)[0];
                }
                sA[a_r][a_c4 * 4 + 0] = av.x;
                sA[a_r][a_c4 * 4 + 1] = av.y;
                sA[a_r][a_c4 * 4 + 2] = av.z;
                sA[a_r][a_c4 * 4 + 3] = av.w;

                const uint4 wvg = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(gr) * kQ4D + k0 + a_c4 * 16));
                const uint4 wvu = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(kQ4MoeFf + gr) * kQ4D + k0 + a_c4 * 16));
                sBg[a_r][a_c4 * 4 + 0] = wvg.x;
                sBg[a_r][a_c4 * 4 + 1] = wvg.y;
                sBg[a_r][a_c4 * 4 + 2] = wvg.z;
                sBg[a_r][a_c4 * 4 + 3] = wvg.w;
                sBu[a_r][a_c4 * 4 + 0] = wvu.x;
                sBu[a_r][a_c4 * 4 + 1] = wvu.y;
                sBu[a_r][a_c4 * 4 + 2] = wvu.z;
                sBu[a_r][a_c4 * 4 + 3] = wvu.w;
                __syncthreads();

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ko = kk * 8;
                    const uint32_t a0 = sA[wm + gid][ko + tid4];
                    const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                    const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                    const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                    const uint32_t* sa0 = &sA[wm + gid][ko];
                    const uint32_t* sa1 = &sA[wm + gid + 8][ko];
                    #pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const int rn = wn + in * 8;
                        q4_mma_m16n8k32_fp8(
                            bg[in][0], bg[in][1], bg[in][2], bg[in][3],
                            a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4],
                            sa0, sa1, &sBg[rn + tid4 * 2][ko], &sBg[rn + tid4 * 2 + 1][ko]);
                        q4_mma_m16n8k32_fp8(
                            bu[in][0], bu[in][1], bu[in][2], bu[in][3],
                            a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4],
                            sa0, sa1, &sBu[rn + tid4 * 2][ko], &sBu[rn + tid4 * 2 + 1][ko]);
                    }
                }
                __syncthreads();
            }

            const float sg = exp_sc[n_blk * 16 + cb];
            const float su = exp_sc[(4 + n_blk) * 16 + cb];
            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc_g[in][0] = fmaf(bg[in][0], sg * sx0, acc_g[in][0]);
                acc_g[in][1] = fmaf(bg[in][1], sg * sx0, acc_g[in][1]);
                acc_g[in][2] = fmaf(bg[in][2], sg * sx1, acc_g[in][2]);
                acc_g[in][3] = fmaf(bg[in][3], sg * sx1, acc_g[in][3]);
                acc_u[in][0] = fmaf(bu[in][0], su * sx0, acc_u[in][0]);
                acc_u[in][1] = fmaf(bu[in][1], su * sx0, acc_u[in][1]);
                acc_u[in][2] = fmaf(bu[in][2], su * sx1, acc_u[in][2]);
                acc_u[in][3] = fmaf(bu[in][3], su * sx1, acc_u[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4MoeFf;
                mid_out[o0 + c0]     = silu_f32(acc_g[in][0]) * acc_u[in][0];
                mid_out[o0 + c0 + 1] = silu_f32(acc_g[in][1]) * acc_u[in][1];
            }
            if (m1 < cnt) {
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4MoeFf;
                mid_out[o1 + c0]     = silu_f32(acc_g[in][2]) * acc_u[in][2];
                mid_out[o1 + c0 + 1] = silu_f32(acc_g[in][3]) * acc_u[in][3];
            }
        }
        __syncthreads();
    }
}

// P12b. Blackwell Native `mxf8f6f4` FP8 Tensor Core Grouped MoE Down (`BM=64, BN=64, K=512`).
// Contiguous-slice non-empty tile queue + `loaded_exp` SMEM `sB` reuse across adjacent M-tiles!
// Grid: `(32, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_moe_fp8_down_grouped(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const uint8_t* __restrict__ mid_fp8,   // [B * 8, 512] E4M3
    const float* __restrict__ mid_sc,      // [B * 8, 4] F32
    const float* __restrict__ top8_w,      // [B, 8]
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ branch_out) {      // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int n_blk = bn >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;        // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sB[64][132];       // Full 64 x 512 e4m3 (128 u32 + 4 pad = 33,792 B)
    __shared__ uint32_t sA[64][36];        // 64 x 128 e4m3 (32 u32 + 4 pad = 9,216 B)
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];
    __shared__ float s_w[64];

    int loaded_exp = -1;
    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;
        const float* exp_sc = down_sc + static_cast<size_t>(exp) * 16u * 4u;

        if (exp != loaded_exp) {
            const uint8_t* exp_fp8 = down_fp8 + static_cast<size_t>(exp) * kQ4D * kQ4MoeFf;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int idx = tid + s * 256;     // 0..2047
                const int wr = idx >> 5;           // 0..63
                const int c4 = idx & 31;           // 0..31 (16 B = 4 u32)
                const uint4 wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
                    exp_fp8 + static_cast<size_t>(bn + wr) * kQ4MoeFf + c4 * 16));
                sB[wr][c4 * 4 + 0] = wv.x;
                sB[wr][c4 * 4 + 1] = wv.y;
                sB[wr][c4 * 4 + 2] = wv.z;
                sB[wr][c4 * 4 + 3] = wv.w;
            }
            loaded_exp = exp;
        }
        if (tid < 64) {
            if (tid < cnt) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl];
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 4; ++cb) {
            // Load 64 rows x 128 e4m3 = 512 uint4 -> 2 uint4 per thread!
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;    // 0..63
                const int c4 = idx & 7;    // 0..7
                uint4 av = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    const size_t pair_idx = static_cast<size_t>(s_tok[r]) * kQ4TopK + s_slot[r];
                    av = reinterpret_cast<const uint4*>(
                        mid_fp8 + pair_idx * kQ4MoeFf + cb * 128 + c4 * 16)[0];
                }
                sA[r][c4 * 4 + 0] = av.x;
                sA[r][c4 * 4 + 1] = av.y;
                sA[r][c4 * 4 + 2] = av.z;
                sA[r][c4 * 4 + 3] = av.w;
            }
            if (tid < 64) {
                const size_t pair_idx = static_cast<size_t>(s_tok[tid]) * kQ4TopK + s_slot[tid];
                s_xsc[tid] = (tid < cnt) ? mid_sc[pair_idx * 4 + cb] : 0.0f;
            }
            __syncthreads();

            float blk[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const int bo = cb * 32 + ko;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                const uint32_t* sa0 = &sA[wm + gid][ko];
                const uint32_t* sa1 = &sA[wm + gid + 8][ko];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_fp8(
                        blk[in][0], blk[in][1], blk[in][2], blk[in][3],
                        a0, a1, a2, a3, sB[rn + gid][bo + tid4], sB[rn + gid][bo + tid4 + 4],
                        sa0, sa1, &sB[rn + tid4 * 2][bo], &sB[rn + tid4 * 2 + 1][bo]);
                }
            }
            const float sc = exp_sc[n_blk * 4 + cb];
            const float sx0 = s_xsc[wm + gid] * sc;
            const float sx1 = s_xsc[wm + gid + 8] * sc;
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[in][0] = fmaf(blk[in][0], sx0, acc[in][0]);
                acc[in][1] = fmaf(blk[in][1], sx0, acc[in][1]);
                acc[in][2] = fmaf(blk[in][2], sx1, acc[in][2]);
                acc[in][3] = fmaf(blk[in][3], sx1, acc[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const float w0 = s_w[m0];
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4D;
                branch_out[o0 + c0]     = w0 * acc[in][0];
                branch_out[o0 + c0 + 1] = w0 * acc[in][1];
            }
            if (m1 < cnt) {
                const float w1 = s_w[m1];
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4D;
                branch_out[o1 + c0]     = w1 * acc[in][2];
                branch_out[o1 + c0 + 1] = w1 * acc[in][3];
            }
        }
        __syncthreads();
    }
}

// P12c. Deterministic 0-ULP Top-8 MoE reduce + Shared Expert gate (replaces non-deterministic atomicAdd).
// Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void q4_pf_moe_reduce8_shared(
    const float* __restrict__ moe_down_out, // [B, 8, 2048]
    const float* __restrict__ sh_out,       // [B, 2048]
    const float* __restrict__ sh_gate,      // [B]
    float* __restrict__ branch_out) {       // [B, 2048]
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    const size_t base = static_cast<size_t>(t) * kQ4TopK * kQ4D + d;
    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        total += moe_down_out[base + static_cast<size_t>(k) * kQ4D];
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + d;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
}

// P13a. Batched BF16 MoE Up+Gate+SwiGLU. Grid: `(64, B * 8)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_bf16_up_swiglu(
    const uint16_t* __restrict__ gate_up_bf16,
    const float* __restrict__ x_f32,       // [B, 2048]
    const int* __restrict__ top8_ids,      // [B, 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int ts = blockIdx.y;
    const int tok = ts >> 3;
    const int exp = top8_ids[ts];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4MoeFf) return;
    const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
    const uint4* wg = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(r) * kQ4D);
    const uint4* wu = reinterpret_cast<const uint4*>(gate_up_bf16 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * kQ4D);
    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < (kQ4D >> 3); i += 32) {
        const uint4 g = wg[i], u = wu[i];
        const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
        ag = fmaf(bf16_to_f32(g.x & 0xFFFFu), x0.x, ag); au = fmaf(bf16_to_f32(u.x & 0xFFFFu), x0.x, au);
        ag = fmaf(bf16_to_f32(g.x >> 16),     x0.y, ag); au = fmaf(bf16_to_f32(u.x >> 16),     x0.y, au);
        ag = fmaf(bf16_to_f32(g.y & 0xFFFFu), x0.z, ag); au = fmaf(bf16_to_f32(u.y & 0xFFFFu), x0.z, au);
        ag = fmaf(bf16_to_f32(g.y >> 16),     x0.w, ag); au = fmaf(bf16_to_f32(u.y >> 16),     x0.w, au);
        ag = fmaf(bf16_to_f32(g.z & 0xFFFFu), x1.x, ag); au = fmaf(bf16_to_f32(u.z & 0xFFFFu), x1.x, au);
        ag = fmaf(bf16_to_f32(g.z >> 16),     x1.y, ag); au = fmaf(bf16_to_f32(u.z >> 16),     x1.y, au);
        ag = fmaf(bf16_to_f32(g.w & 0xFFFFu), x1.z, ag); au = fmaf(bf16_to_f32(u.w & 0xFFFFu), x1.z, au);
        ag = fmaf(bf16_to_f32(g.w >> 16),     x1.w, ag); au = fmaf(bf16_to_f32(u.w >> 16),     x1.w, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        mid_out[static_cast<size_t>(ts) * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// P13b. Batched BF16 MoE Down+Reduce. Grid: `(256, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_bf16_down_reduce(
    const uint16_t* __restrict__ down_bf16,
    const float* __restrict__ mid_in,      // [B, 8, 512]
    const int* __restrict__ top8_ids,      // [B, 8]
    const float* __restrict__ top8_w,      // [B, 8]
    const float* __restrict__ sh_out,      // [B, 2048]
    const float* __restrict__ sh_gate,     // [B]
    float* __restrict__ branch_out) {      // [B, 2048]
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4D) return;
    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[t * kQ4TopK + k];
        const uint4* w4 = reinterpret_cast<const uint4*>(
            down_bf16 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf);
        const float4* x4 = reinterpret_cast<const float4*>(
            mid_in + (static_cast<size_t>(t) * kQ4TopK + k) * kQ4MoeFf);
        float acc = 0.0f;
        for (int i = lane; i < (kQ4MoeFf >> 3); i += 32) {
            const uint4 wv = w4[i];
            const float4 x0 = x4[i * 2 + 0], x1 = x4[i * 2 + 1];
            acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), x0.x, acc);
            acc = fmaf(bf16_to_f32(wv.x >> 16),     x0.y, acc);
            acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), x0.z, acc);
            acc = fmaf(bf16_to_f32(wv.y >> 16),     x0.w, acc);
            acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), x1.x, acc);
            acc = fmaf(bf16_to_f32(wv.z >> 16),     x1.y, acc);
            acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), x1.z, acc);
            acc = fmaf(bf16_to_f32(wv.w >> 16),     x1.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) total = fmaf(top8_w[t * kQ4TopK + k], acc, total);
    }
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * kQ4D + r;
        branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
    }
}

// P14a. Batched FLIST FWHT-128 INT8 Quantize for `N` vectors of `cols` floats.
// Grid: `(cols / 128, N)`, Block: `32`.
extern "C" __global__ void q4_pf_flist_quant_act_fwht128(
    const float* __restrict__ x_f32,       // [N, cols]
    int32_t* __restrict__ x_q_i32,         // [N, cols / 4]
    float* __restrict__ x_scales,          // [N, cols / 128]
    int cols) {
    const int g = blockIdx.x;
    const int n = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_groups = cols >> 7;
    const float* src = x_f32 + static_cast<size_t>(n) * cols + g * 128;
    float a0 = src[lane * 4 + 0];
    float a1 = src[lane * 4 + 1];
    float a2 = src[lane * 4 + 2];
    float a3 = src[lane * 4 + 3];
    fwht128_warp4(a0, a1, a2, a3, lane);
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) x_scales[static_cast<size_t>(n) * n_groups + g] = sc;
    auto q8 = [&](float v) -> uint32_t {
        int qi = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint32_t packed = q8(a0) | (q8(a1) << 8) | (q8(a2) << 16) | (q8(a3) << 24);
    x_q_i32[static_cast<size_t>(n) * (cols >> 2) + g * 32 + lane] = static_cast<int32_t>(packed);
}

// P14b. Batched FLIST-v2 MoE Up+Gate+SwiGLU. Grid: `(32, B * 8)`, Block: `256` (16 rows/CTA, 16 threads/row).
extern "C" __global__ void __launch_bounds__(256, 4) q4_pf_moe_flist_up_swiglu(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,   // [B, 512]
    const float* __restrict__ x_scales,    // [B, 16]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ top8_ids,      // [B, 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int ts = blockIdx.y;
    const int tok = ts >> 3;
    const int exp = top8_ids[ts];
    const int tid = threadIdx.x;

    __shared__ uint8_t s_lut[256];
    __shared__ int32_t s_xq[512];
    __shared__ float s_xsc[16];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    s_xq[tid] = x_q_i32[static_cast<size_t>(tok) * 512 + tid];
    s_xq[tid + 256] = x_q_i32[static_cast<size_t>(tok) * 512 + tid + 256];
    if (tid < 16) s_xsc[tid] = x_scales[static_cast<size_t>(tok) * 16 + tid];
    __syncthreads();

    const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
    const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
    const size_t gw = static_cast<size_t>(half_bpw) * 2u;

    const int row_in_cta = tid >> 4;
    const int g = tid & 15;
    const int r = blockIdx.x * 16 + row_in_cta;
    if (r >= kQ4MoeFf) return;

    const int rg = r;
    const int ru = kQ4MoeFf + r;
    const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * gw;
    const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * gw;
    const int32_t dg = q4_flist_dp4a_group128(cg, s_xq + g * 32, s_lut, half_bpw);
    const int32_t du = q4_flist_dp4a_group128(cu, s_xq + g * 32, s_lut, half_bpw);
    const float qg = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
    const float qu = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
    float ag = static_cast<float>(dg) * qg * s_xsc[g];
    float au = static_cast<float>(du) * qu * s_xsc[g];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, off);
        au += __shfl_xor_sync(0xffffffffu, au, off);
    }
    if (g == 0) {
        ag *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg];
        au *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru];
        mid_out[static_cast<size_t>(ts) * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// P14c. Batched FLIST-v2 MoE Down+Reduce. Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_flist_down_reduce(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32, // [B * 8, 128]
    const float* __restrict__ mid_scales,  // [B * 8, 4]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ top8_ids,      // [B, 8]
    const float* __restrict__ top8_w,      // [B, 8]
    const float* __restrict__ sh_out,      // [B, 2048]
    const float* __restrict__ sh_gate,     // [B]
    float* __restrict__ branch_out) {      // [B, 2048]
    const int t = blockIdx.y;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const int tid = threadIdx.x;

    __shared__ uint8_t s_lut[256];
    __shared__ int32_t s_mq[kQ4TopK * 128];
    __shared__ float s_msc[kQ4TopK * 4];
    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    const size_t base_q = static_cast<size_t>(t) * kQ4TopK * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_mq[i * 256 + tid] = mid_q_i32[base_q + i * 256 + tid];
    if (tid < kQ4TopK * 4) s_msc[tid] = mid_scales[static_cast<size_t>(t) * kQ4TopK * 4 + tid];
    __syncthreads();

    if (r >= kQ4D) return;
    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[t * kQ4TopK + k];
        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t word_off = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* r_codes = w2_codes + word_off + static_cast<size_t>(r) * (4u * gw);
        const size_t g_base = (static_cast<size_t>(exp) * kQ4D + r) * 4u;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int32_t dot = q4_flist_dp4a_group128(
                r_codes + g * gw, s_mq + k * 128 + g * 32, s_lut, half_bpw);
            const float gsc = static_cast<float>(q4_ld_u8(w2_u8_scales, g_base + g));
            acc = fmaf(static_cast<float>(dot) * gsc, s_msc[k * 4 + g], acc);
        }
        acc *= w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];
        total = fmaf(top8_w[t * kQ4TopK + k], acc, total);
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
}

// P14d. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Up+Gate+SwiGLU
// (`m16n8k32.s32.s8.s8.s32`, `BM=64, BN=64, BK=128`, `28.5 KiB` SMEM -> `2 CTAs/SM`, `64 KiB` L1 intact!).
// - Contiguous non-empty `(exp, mt)` tile queue eliminates the `8.57 ms` hot-expert straggler tail!
// - ALL 256 threads cooperatively load `sA` AND unpack 128 FLIST weight groups in parallel via
//   16-bit trellis state seeding (`q4_flist_unpack_group128_half_u32` -> 2x faster FLIST unpack, 0-ULP!).
// Grid: `(8, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_flist_up_grouped_tc(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,   // [B, 512]
    const float* __restrict__ x_scales,    // [B, 16]
    const uint8_t* __restrict__ lut_u8,
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;       // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;        // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];
    __shared__ uint32_t sBg[64][36];
    __shared__ uint32_t sBu[64][36];
    __shared__ uint8_t s_lut[256];
    __shared__ float s_xsc[64];
    __shared__ float s_wg[64], s_wu[64];
    __shared__ int s_tok[64], s_slot[64];

    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    __syncthreads();

    const int half_id = tid >> 7;          // 0 or 1 (`2` threads per 128-weight FLIST group!)
    const int grp_id = tid & 127;          // 0..127 (`0..63` = gate, `64..127` = up)
    const int is_up = grp_id >> 6;
    const int wr = grp_id & 63;
    const int gr = (is_up ? kQ4MoeFf : 0) + bn + wr;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;

        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float acc_u[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 16; ++cb) {
            // 1. All 256 threads load `sA[64][32]` (`2` uint4/thread) + `s_xsc[64]`
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511 (64 rows x 8 uint4)
                const int r = idx >> 3;        // 0..63
                const int c4 = idx & 7;        // 0..7 (4 u32)
                uint4 xv = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    xv = reinterpret_cast<const uint4*>(
                        x_q_i32 + static_cast<size_t>(s_tok[r]) * 512 + cb * 32 + c4 * 4)[0];
                }
                sA[r][c4 * 4 + 0] = xv.x;
                sA[r][c4 * 4 + 1] = xv.y;
                sA[r][c4 * 4 + 2] = xv.z;
                sA[r][c4 * 4 + 3] = xv.w;
            }
            if (tid < 64) {
                s_xsc[tid] = (tid < cnt) ? x_scales[static_cast<size_t>(s_tok[tid]) * 16 + cb] : 0.0f;
            }

            // 2. All 256 threads unpack `128` FLIST weight groups (`64` weights/thread -> 2x faster!)
            const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(gr) * 16u + cb) * gw;
            uint32_t* dst = is_up ? &sBu[wr][0] : &sBg[wr][0];
            q4_flist_unpack_group128_half_u32(cg, s_lut, half_bpw, half_id, dst);
            if (half_id == 0) {
                const float gsc = static_cast<float>(
                    q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + gr) * 16u + cb));
                if (is_up) s_wu[wr] = gsc; else s_wg[wr] = gsc;
            }
            __syncthreads();

            int32_t dg[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            int32_t du[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_s8(
                        dg[in][0], dg[in][1], dg[in][2], dg[in][3],
                        a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                    q4_mma_m16n8k32_s8(
                        du[in][0], du[in][1], du[in][2], du[in][3],
                        a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                }
            }

            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rl = wn + in * 8 + tid4 * 2;
                const float wg0 = s_wg[rl + 0], wg1 = s_wg[rl + 1];
                const float wu0 = s_wu[rl + 0], wu1 = s_wu[rl + 1];
                acc_g[in][0] = fmaf(static_cast<float>(dg[in][0]) * wg0, sx0, acc_g[in][0]);
                acc_g[in][1] = fmaf(static_cast<float>(dg[in][1]) * wg1, sx0, acc_g[in][1]);
                acc_g[in][2] = fmaf(static_cast<float>(dg[in][2]) * wg0, sx1, acc_g[in][2]);
                acc_g[in][3] = fmaf(static_cast<float>(dg[in][3]) * wg1, sx1, acc_g[in][3]);
                acc_u[in][0] = fmaf(static_cast<float>(du[in][0]) * wu0, sx0, acc_u[in][0]);
                acc_u[in][1] = fmaf(static_cast<float>(du[in][1]) * wu1, sx0, acc_u[in][1]);
                acc_u[in][2] = fmaf(static_cast<float>(du[in][2]) * wu0, sx1, acc_u[in][2]);
                acc_u[in][3] = fmaf(static_cast<float>(du[in][3]) * wu1, sx1, acc_u[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            const float rg0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0];
            const float rg1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + c0 + 1];
            const float ru0 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0];
            const float ru1 = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + c0 + 1];
            if (m0 < cnt) {
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4MoeFf;
                mid_out[o0 + c0]     = silu_f32(acc_g[in][0] * rg0) * (acc_u[in][0] * ru0);
                mid_out[o0 + c0 + 1] = silu_f32(acc_g[in][1] * rg1) * (acc_u[in][1] * ru1);
            }
            if (m1 < cnt) {
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4MoeFf;
                mid_out[o1 + c0]     = silu_f32(acc_g[in][2] * rg0) * (acc_u[in][2] * ru0);
                mid_out[o1 + c0 + 1] = silu_f32(acc_g[in][3] * rg1) * (acc_u[in][3] * ru1);
            }
        }
        __syncthreads();
    }
}

// P14e. Expert-Grouped Blackwell INT8 Tensor Core FLIST-v2 MoE Down (`BM=64, BN=64, K=512`).
// Contiguous non-empty tile queue + `loaded_exp` SMEM `sB` reuse across adjacent M-tiles!
// Grid: `(32, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 1) q4_pf_moe_flist_down_grouped_tc(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32, // [B * 8, 128]
    const float* __restrict__ mid_scales,  // [B * 8, 4]
    const uint8_t* __restrict__ lut_u8,
    const float* __restrict__ top8_w,      // [B, 8]
    const int* __restrict__ exp_offsets,   // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ branch_out) {      // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sB[64][132];       // Full 64 x 512 int8 (128 u32 + 4 pad = 33,792 B)
    __shared__ uint32_t sA[64][36];        // 64 x 128 int8 (9,216 B)
    __shared__ uint8_t s_lut[256];
    __shared__ float s_wb[64][4];
    __shared__ float s_xsc[64];
    __shared__ int s_tok[64], s_slot[64];
    __shared__ float s_w[64];

    if (tid < 64) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = reinterpret_cast<const uint32_t*>(lut_u8)[tid];
    }
    __syncthreads();

    int loaded_exp = -1;
    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        if (exp != loaded_exp) {
            const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
            const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
            const size_t gw = static_cast<size_t>(half_bpw) * 2u;
            const int wr = tid >> 2;           // 0..63
            const int cb = tid & 3;            // 0..3
            const int gr = bn + wr;
            const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(gr) * 4u + cb) * gw;
            q4_flist_unpack_group128_u32(cw, s_lut, half_bpw, &sB[wr][cb * 32]);
            s_wb[wr][cb] = static_cast<float>(q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + gr) * 4u + cb));
            loaded_exp = exp;
        }
        if (tid < 64) {
            if (tid < cnt) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl];
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int cb = 0; cb < 4; ++cb) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511
                const int r = idx >> 3;        // 0..63
                const int c4 = idx & 7;        // 0..7
                uint4 xv = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    const size_t pair_idx = static_cast<size_t>(s_tok[r]) * kQ4TopK + s_slot[r];
                    xv = reinterpret_cast<const uint4*>(
                        mid_q_i32 + pair_idx * 128 + cb * 32 + c4 * 4)[0];
                }
                sA[r][c4 * 4 + 0] = xv.x;
                sA[r][c4 * 4 + 1] = xv.y;
                sA[r][c4 * 4 + 2] = xv.z;
                sA[r][c4 * 4 + 3] = xv.w;
            }
            if (tid < 64) {
                const size_t pair_idx = static_cast<size_t>(s_tok[tid]) * kQ4TopK + s_slot[tid];
                s_xsc[tid] = (tid < cnt) ? mid_scales[pair_idx * 4 + cb] : 0.0f;
            }
            __syncthreads();

            int32_t d_blk[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const int bo = cb * 32 + ko;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k32_s8(
                        d_blk[in][0], d_blk[in][1], d_blk[in][2], d_blk[in][3],
                        a0, a1, a2, a3, sB[rn + gid][bo + tid4], sB[rn + gid][bo + tid4 + 4]);
                }
            }

            const float sx0 = s_xsc[wm + gid];
            const float sx1 = s_xsc[wm + gid + 8];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int rl = wn + in * 8 + tid4 * 2;
                const float wb0 = s_wb[rl + 0][cb];
                const float wb1 = s_wb[rl + 1][cb];
                acc[in][0] = fmaf(static_cast<float>(d_blk[in][0]) * wb0, sx0, acc[in][0]);
                acc[in][1] = fmaf(static_cast<float>(d_blk[in][1]) * wb1, sx0, acc[in][1]);
                acc[in][2] = fmaf(static_cast<float>(d_blk[in][2]) * wb0, sx1, acc[in][2]);
                acc[in][3] = fmaf(static_cast<float>(d_blk[in][3]) * wb1, sx1, acc[in][3]);
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            const float rs0 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0];
            const float rs1 = w2_row_scales[static_cast<size_t>(exp) * kQ4D + c0 + 1];
            if (m0 < cnt) {
                const float w0 = s_w[m0];
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4D;
                branch_out[o0 + c0]     = w0 * (acc[in][0] * rs0);
                branch_out[o0 + c0 + 1] = w0 * (acc[in][1] * rs1);
            }
            if (m1 < cnt) {
                const float w1 = s_w[m1];
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4D;
                branch_out[o1 + c0]     = w1 * (acc[in][2] * rs0);
                branch_out[o1 + c0 + 1] = w1 * (acc[in][3] * rs1);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Phase 3 (v2.4.3): Multi-Slot C = 1..4 Weight-Sharing Decode GEMV (0-ULP == C=1)
// ============================================================================

// M1. Weight-sharing BF16 GEMV for `C in 1..=4` concurrent slots (loads each weight ONCE!).
// Grid: `(ceil(rows / 8), 1)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_c4(
    const uint16_t* __restrict__ w_bf16, // [rows, cols]
    const float* __restrict__ x,         // [C, cols]
    float* __restrict__ y,               // [C, rows]
    int rows,
    int cols,
    int C,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const int n8 = cols >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + (C > 1 ? static_cast<size_t>(cols) : 0u));
    const float4* x2 = reinterpret_cast<const float4*>(x + (C > 2 ? static_cast<size_t>(2) * cols : 0u));
    const float4* x3 = reinterpret_cast<const float4*>(x + (C > 3 ? static_cast<size_t>(3) * cols : 0u));

    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = w4[i];
        const float f0 = bf16_to_f32(wv.x & 0xFFFFu);
        const float f1 = bf16_to_f32(wv.x >> 16);
        const float f2 = bf16_to_f32(wv.y & 0xFFFFu);
        const float f3 = bf16_to_f32(wv.y >> 16);
        const float f4 = bf16_to_f32(wv.z & 0xFFFFu);
        const float f5 = bf16_to_f32(wv.z >> 16);
        const float f6 = bf16_to_f32(wv.w & 0xFFFFu);
        const float f7 = bf16_to_f32(wv.w >> 16);
        {
            const float4 a = x0[i * 2 + 0], b = x0[i * 2 + 1];
            acc0 = fmaf(f0, a.x, acc0); acc0 = fmaf(f1, a.y, acc0);
            acc0 = fmaf(f2, a.z, acc0); acc0 = fmaf(f3, a.w, acc0);
            acc0 = fmaf(f4, b.x, acc0); acc0 = fmaf(f5, b.y, acc0);
            acc0 = fmaf(f6, b.z, acc0); acc0 = fmaf(f7, b.w, acc0);
        }
        if (C > 1) {
            const float4 a = x1[i * 2 + 0], b = x1[i * 2 + 1];
            acc1 = fmaf(f0, a.x, acc1); acc1 = fmaf(f1, a.y, acc1);
            acc1 = fmaf(f2, a.z, acc1); acc1 = fmaf(f3, a.w, acc1);
            acc1 = fmaf(f4, b.x, acc1); acc1 = fmaf(f5, b.y, acc1);
            acc1 = fmaf(f6, b.z, acc1); acc1 = fmaf(f7, b.w, acc1);
        }
        if (C > 2) {
            const float4 a = x2[i * 2 + 0], b = x2[i * 2 + 1];
            acc2 = fmaf(f0, a.x, acc2); acc2 = fmaf(f1, a.y, acc2);
            acc2 = fmaf(f2, a.z, acc2); acc2 = fmaf(f3, a.w, acc2);
            acc2 = fmaf(f4, b.x, acc2); acc2 = fmaf(f5, b.y, acc2);
            acc2 = fmaf(f6, b.z, acc2); acc2 = fmaf(f7, b.w, acc2);
        }
        if (C > 3) {
            const float4 a = x3[i * 2 + 0], b = x3[i * 2 + 1];
            acc3 = fmaf(f0, a.x, acc3); acc3 = fmaf(f1, a.y, acc3);
            acc3 = fmaf(f2, a.z, acc3); acc3 = fmaf(f3, a.w, acc3);
            acc3 = fmaf(f4, b.x, acc3); acc3 = fmaf(f5, b.y, acc3);
            acc3 = fmaf(f6, b.z, acc3); acc3 = fmaf(f7, b.w, acc3);
        }
    }

    auto fin = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    acc0 = warp_sum(acc0);
    if (lane == 0) y[r] = fin(acc0);
    if (C > 1) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y[static_cast<size_t>(rows) + r] = fin(acc1);
    }
    if (C > 2) {
        acc2 = warp_sum(acc2);
        if (lane == 0) y[static_cast<size_t>(2) * rows + r] = fin(acc2);
    }
    if (C > 3) {
        acc3 = warp_sum(acc3);
        if (lane == 0) y[static_cast<size_t>(3) * rows + r] = fin(acc3);
    }
}

// M2. Weight-sharing Q8 GEMV for `C in 1..=4` concurrent slots via SMEM Block-128 `__dp4a` (`0-ULP == q4_q8_gemv`).
// Grid: `(ceil(rows / 8), 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_q8_gemv_c4(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int C,
    int post_op) {
    __shared__ int32_t sx_q[4][1024];
    __shared__ float sx_sc[4][32];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = cols >> 7;
    for (int c = 0; c < C; ++c) {
        const float* xc = x + static_cast<size_t>(c) * cols;
        for (int g = warp; g < n_blk; g += 8) {
            const float4 xv = reinterpret_cast<const float4*>(xc + g * 128 + lane * 4)[0];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) sx_sc[c][g] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            sx_q[c][g * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    __syncthreads();

    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r) * cols);
    const int n16 = cols >> 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const int g = i >> 3;
        {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[0][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[0][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[0][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[0][i * 4 + 3], d);
            acc0 = fmaf(static_cast<float>(d), sx_sc[0][g], acc0);
        }
        if (C > 1) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[1][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[1][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[1][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[1][i * 4 + 3], d);
            acc1 = fmaf(static_cast<float>(d), sx_sc[1][g], acc1);
        }
        if (C > 2) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[2][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[2][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[2][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[2][i * 4 + 3], d);
            acc2 = fmaf(static_cast<float>(d), sx_sc[2][g], acc2);
        }
        if (C > 3) {
            int32_t d = __dp4a(static_cast<int32_t>(wv.x), sx_q[3][i * 4 + 0], 0);
            d = __dp4a(static_cast<int32_t>(wv.y), sx_q[3][i * 4 + 1], d);
            d = __dp4a(static_cast<int32_t>(wv.z), sx_q[3][i * 4 + 2], d);
            d = __dp4a(static_cast<int32_t>(wv.w), sx_q[3][i * 4 + 3], d);
            acc3 = fmaf(static_cast<float>(d), sx_sc[3][g], acc3);
        }
    }

    const float sc = row_scales[r];
    auto fin = [&](float v) -> float {
        v *= sc;
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };

    acc0 = warp_sum(acc0);
    if (lane == 0) y[r] = fin(acc0);
    if (C > 1) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y[static_cast<size_t>(rows) + r] = fin(acc1);
    }
    if (C > 2) {
        acc2 = warp_sum(acc2);
        if (lane == 0) y[static_cast<size_t>(2) * rows + r] = fin(acc2);
    }
    if (C > 3) {
        acc3 = warp_sum(acc3);
        if (lane == 0) y[static_cast<size_t>(3) * rows + r] = fin(acc3);
    }
}

// M3. Split-K Small-Rows BF16 GEMV for `C in 1..=4` concurrent slots (0-ULP == q4_bf16_gemv_small).
// Grid: `(rows, 1)`, Block: `256` (8 warps = 1 row/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_small_c4(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int C,
    int post_op) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const int n8 = cols >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + (C > 1 ? static_cast<size_t>(cols) : 0u));
    const float4* x2 = reinterpret_cast<const float4*>(x + (C > 2 ? static_cast<size_t>(2) * cols : 0u));
    const float4* x3 = reinterpret_cast<const float4*>(x + (C > 3 ? static_cast<size_t>(3) * cols : 0u));

    for (int i = tid; i < n8; i += 256) {
        const uint4 wv = w4[i];
        const float f0 = bf16_to_f32(wv.x & 0xFFFFu);
        const float f1 = bf16_to_f32(wv.x >> 16);
        const float f2 = bf16_to_f32(wv.y & 0xFFFFu);
        const float f3 = bf16_to_f32(wv.y >> 16);
        const float f4 = bf16_to_f32(wv.z & 0xFFFFu);
        const float f5 = bf16_to_f32(wv.z >> 16);
        const float f6 = bf16_to_f32(wv.w & 0xFFFFu);
        const float f7 = bf16_to_f32(wv.w >> 16);
        {
            const float4 a = x0[i * 2 + 0], b = x0[i * 2 + 1];
            acc0 = fmaf(f0, a.x, acc0); acc0 = fmaf(f1, a.y, acc0);
            acc0 = fmaf(f2, a.z, acc0); acc0 = fmaf(f3, a.w, acc0);
            acc0 = fmaf(f4, b.x, acc0); acc0 = fmaf(f5, b.y, acc0);
            acc0 = fmaf(f6, b.z, acc0); acc0 = fmaf(f7, b.w, acc0);
        }
        if (C > 1) {
            const float4 a = x1[i * 2 + 0], b = x1[i * 2 + 1];
            acc1 = fmaf(f0, a.x, acc1); acc1 = fmaf(f1, a.y, acc1);
            acc1 = fmaf(f2, a.z, acc1); acc1 = fmaf(f3, a.w, acc1);
            acc1 = fmaf(f4, b.x, acc1); acc1 = fmaf(f5, b.y, acc1);
            acc1 = fmaf(f6, b.z, acc1); acc1 = fmaf(f7, b.w, acc1);
        }
        if (C > 2) {
            const float4 a = x2[i * 2 + 0], b = x2[i * 2 + 1];
            acc2 = fmaf(f0, a.x, acc2); acc2 = fmaf(f1, a.y, acc2);
            acc2 = fmaf(f2, a.z, acc2); acc2 = fmaf(f3, a.w, acc2);
            acc2 = fmaf(f4, b.x, acc2); acc2 = fmaf(f5, b.y, acc2);
            acc2 = fmaf(f6, b.z, acc2); acc2 = fmaf(f7, b.w, acc2);
        }
        if (C > 3) {
            const float4 a = x3[i * 2 + 0], b = x3[i * 2 + 1];
            acc3 = fmaf(f0, a.x, acc3); acc3 = fmaf(f1, a.y, acc3);
            acc3 = fmaf(f2, a.z, acc3); acc3 = fmaf(f3, a.w, acc3);
            acc3 = fmaf(f4, b.x, acc3); acc3 = fmaf(f5, b.y, acc3);
            acc3 = fmaf(f6, b.z, acc3); acc3 = fmaf(f7, b.w, acc3);
        }
    }

    acc0 = warp_sum(acc0);
    if (C > 1) acc1 = warp_sum(acc1);
    if (C > 2) acc2 = warp_sum(acc2);
    if (C > 3) acc3 = warp_sum(acc3);

    __shared__ float s_w[4][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_w[0][w] = acc0;
        if (C > 1) s_w[1][w] = acc1;
        if (C > 2) s_w[2][w] = acc2;
        if (C > 3) s_w[3][w] = acc3;
    }
    __syncthreads();
    if (tid < C) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[tid][i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[static_cast<size_t>(tid) * rows + r] = tot;
    }
}

// ============================================================================
// Issue #491 (v2.5.1): Decode Kernel Fusion + 8-Col Value-Tile GDN Verify
// ============================================================================

// F1. Fused Dual Small-Rows BF16 GEMV (0-ULP == two q4_bf16_gemv_small launches!).
// Eliminates 160 launches/tok: HC mix_down+block_inj (80), GDN in_proj_a+b (30),
// QSA k_proj+v_proj (10), MoE router_gate+shared_gate (40).
// Grid: `(rows_a + rows_b, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_small_pair(
    const uint16_t* __restrict__ wa_bf16,
    const uint16_t* __restrict__ wb_bf16,
    const float* __restrict__ x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int rows_a,
    int rows_b,
    int cols,
    int post_op_a,
    int post_op_b) {
    const int idx = blockIdx.x;
    const bool is_b = (idx >= rows_a);
    const int r = is_b ? (idx - rows_a) : idx;
    if (is_b ? (r >= rows_b) : (r >= rows_a)) return;
    const uint16_t* w_bf16 = is_b ? wb_bf16 : wa_bf16;
    float* y = is_b ? yb : ya;
    const int post_op = is_b ? post_op_b : post_op_a;

    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv0.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv0.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv0.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv0.w, acc);
        acc = fmaf(bf16_to_f32(wv.z & 0xFFFFu), xv1.x, acc);
        acc = fmaf(bf16_to_f32(wv.z >> 16),     xv1.y, acc);
        acc = fmaf(bf16_to_f32(wv.w & 0xFFFFu), xv1.z, acc);
        acc = fmaf(bf16_to_f32(wv.w >> 16),     xv1.w, acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[r] = tot;
    }
}

// F2. Fused Shared-Expert Gate+Up+SwiGLU BF16 GEMV (0-ULP == 2x q4_bf16_gemv_small + shared_swiglu!).
// Eliminates 80 launches/tok (40 up_proj + 40 shared_swiglu) and reads `x[2048]` once.
// Grid: `(rows, 1)` (512 CTAs), Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_shared_gate_up_swiglu(
    const uint16_t* __restrict__ wg_bf16,
    const uint16_t* __restrict__ wu_bf16,
    const float* __restrict__ x,
    float* __restrict__ mid_out,
    int rows,
    int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_bf16 + static_cast<size_t>(r) * cols);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = cols >> 3;
    float ag = 0.0f, au = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        const uint4 gv = q4_ld_stream_u4(wg4 + i);
        const uint4 uv = q4_ld_stream_u4(wu4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        ag = fmaf(bf16_to_f32(gv.x & 0xFFFFu), xv0.x, ag); au = fmaf(bf16_to_f32(uv.x & 0xFFFFu), xv0.x, au);
        ag = fmaf(bf16_to_f32(gv.x >> 16),     xv0.y, ag); au = fmaf(bf16_to_f32(uv.x >> 16),     xv0.y, au);
        ag = fmaf(bf16_to_f32(gv.y & 0xFFFFu), xv0.z, ag); au = fmaf(bf16_to_f32(uv.y & 0xFFFFu), xv0.z, au);
        ag = fmaf(bf16_to_f32(gv.y >> 16),     xv0.w, ag); au = fmaf(bf16_to_f32(uv.y >> 16),     xv0.w, au);
        ag = fmaf(bf16_to_f32(gv.z & 0xFFFFu), xv1.x, ag); au = fmaf(bf16_to_f32(uv.z & 0xFFFFu), xv1.x, au);
        ag = fmaf(bf16_to_f32(gv.z >> 16),     xv1.y, ag); au = fmaf(bf16_to_f32(uv.z >> 16),     xv1.y, au);
        ag = fmaf(bf16_to_f32(gv.w & 0xFFFFu), xv1.z, ag); au = fmaf(bf16_to_f32(uv.w & 0xFFFFu), xv1.z, au);
        ag = fmaf(bf16_to_f32(gv.w >> 16),     xv1.w, ag); au = fmaf(bf16_to_f32(uv.w >> 16),     xv1.w, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    __shared__ float sg[8], su[8];
    if ((tid & 31) == 0) {
        sg[tid >> 5] = ag;
        su[tid >> 5] = au;
    }
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tg += sg[i]; tu += su[i]; }
        mid_out[r] = silu_f32(tg) * tu;
    }
}

// F3. Issue #491 Insight B: 8-Column Value-Tile GDN Verify + 16-Token SMEM Staging (`0-ULP == q4_gdn_decode_step!`).
// Grid: `(32 * 16 = 512, 1)` (32 heads x 16 value tiles of 8 rows), Block: `256` (8 warps = 1 row/warp).
// Stages 16 tokens of `(q, k, decay, beta)` in SMEM (`16.2 KiB`) across the 8 warps so `q/k` global loads
// and `softplus/__expf/sigmoid` are executed ONCE per CTA instead of 8x!
extern "C" __global__ void __launch_bounds__(256, 4) q4_gdn_verify_8col(
    const float* __restrict__ qkv_norm,    // [B, 8192] (post conv+silu+L2norm)
    const float* __restrict__ a_raw,       // [B, 32]
    const float* __restrict__ b_raw,       // [B, 32]
    const uint16_t* __restrict__ a_log,    // [32]
    const uint16_t* __restrict__ dt_bias,  // [32]
    float* __restrict__ ssm_state,         // [32, 128, 128]
    float* __restrict__ raw_out,           // [B, 4096]
    int B) {
    const int hv = blockIdx.x >> 4;        // 0..31
    const int tile = blockIdx.x & 15;      // 0..15 (8 rows per tile)
    const int hk = hv >> 1;                // 0..15
    const int warp = threadIdx.x >> 5;     // 0..7
    const int lane = threadIdx.x & 31;     // 0..31 (handles 4 cols = float4)
    const int row = tile * 8 + warp;       // 0..127

    float* S_row = ssm_state + (static_cast<size_t>(hv) * 128u + row) * 128u;
    float4 s = reinterpret_cast<float4*>(S_row)[lane];

    const float al = ptx_exp(bf16_to_f32(a_log[hv]));
    const float db = bf16_to_f32(dt_bias[hv]);

    __shared__ float4 s_q[16][32];
    __shared__ float4 s_k[16][32];
    __shared__ float s_dec[16];
    __shared__ float s_bet[16];

    for (int t0 = 0; t0 < B; t0 += 16) {
        const int cnt = (B - t0 < 16) ? (B - t0) : 16;
        // 8 warps cooperate to load 16 tokens of (q, k) -> 2 tokens per warp!
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int j = warp * 2 + u;
            if (j < cnt) {
                const float* base = qkv_norm + static_cast<size_t>(t0 + j) * 8192u;
                s_q[j][lane] = reinterpret_cast<const float4*>(base + hk * 128)[lane];
                s_k[j][lane] = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
            }
        }
        if (warp == 0 && lane < cnt) {
            const int t = t0 + lane;
            const float sp = softplus_f32(a_raw[t * 32 + hv] + db);
            s_dec[lane] = ptx_exp(-al * sp);
            s_bet[lane] = sigmoid_f32(b_raw[t * 32 + hv]);
        }
        __syncthreads();

        for (int j = 0; j < cnt; ++j) {
            const int t = t0 + j;
            const float4 qv = s_q[j][lane];
            const float4 kv = s_k[j][lane];
            const float v_row = qkv_norm[static_cast<size_t>(t) * 8192u + 4096u + hv * 128 + row];
            const float decay = s_dec[j];
            const float beta = s_bet[j];

            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            float pred = fmaf(s.x, kv.x, fmaf(s.y, kv.y, fmaf(s.z, kv.z, s.w * kv.w)));
            pred = warp_sum(pred);
            const float delta = (v_row - pred) * beta;
            s.x = fmaf(delta, kv.x, s.x);
            s.y = fmaf(delta, kv.y, s.y);
            s.z = fmaf(delta, kv.z, s.z);
            s.w = fmaf(delta, kv.w, s.w);

            float y = fmaf(s.x, qv.x, fmaf(s.y, qv.y, fmaf(s.z, qv.z, s.w * qv.w)));
            y = warp_sum(y);
            if (lane == 0) {
                raw_out[static_cast<size_t>(t) * 4096u + hv * 128 + row] = y;
            }
        }
        __syncthreads();
    }
    reinterpret_cast<float4*>(S_row)[lane] = s;
}

// ============================================================================
// Phase 4 (v2.5.2): Qwen4-35B-A3B Built-in MTP Drafter Fusion Kernels
// ============================================================================

// M4. Zero-centered RMSNorm for MTP (`dim = 2048` or `8192`).
// Grid: `(1, 1)`, Block: `256`.
extern "C" __global__ void q4_mtp_rmsnorm(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ gamma_bf16,
    float* __restrict__ y_out,
    int dim,
    int zero_centered) {
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x_in[i];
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
        inv_rms = ptx_rsqrt_nr(tot * ptx_rcp_nr(static_cast<float>(dim)) + 1e-6f);
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int i = tid; i < dim; i += 256) {
        const float g = bf16_to_f32(gamma_bf16[i]) + (zero_centered ? 1.0f : 0.0f);
        y_out[i] = x_in[i] * ir * g;
    }
}

// M5. Fuse MTP `fc_hidden(h_s) + fc_embedding(e)` into 4-stream HC state `[4, 2048]`.
// Grid: `(8, 4)`, Block: `256`.
extern "C" __global__ void q4_mtp_fuse_hc(
    const float* __restrict__ h_proj,      // [4, 2048]
    const float* __restrict__ e_proj,      // [2048]
    float* __restrict__ hc_out) {          // [4, 2048]
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int s = blockIdx.y;
    if (d >= kQ4D) return;
    hc_out[s * kQ4D + d] = h_proj[s * kQ4D + d] + e_proj[d];
}

// M6. Lookup 1 token BF16 embedding -> F32 `[2048]` (for MTP input).
// Grid: `(8, 1)`, Block: `256`.
extern "C" __global__ void q4_mtp_embed_f32(
    const uint16_t* __restrict__ embed_bf16,
    int tok_id,
    float* __restrict__ out_f32) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= kQ4D) return;
    out_f32[d] = bf16_to_f32(embed_bf16[static_cast<size_t>(tok_id) * kQ4D + d]);
}

// ============================================================================
// Phase 5 (v2.5.3 / v2.5.4): Native ModelOpt NVFP4 (PRMT Register Decode + BM=64 TC)
// ============================================================================

// N1. Decode Top-8 NVFP4 MoE Up + Gate + SwiGLU (Register PRMT E2M1 + Streaming u2, 0-ULP Exact).
// Grid: `(64, 8)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_up_swiglu(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2] (gate_sc2, up_sc2)
    const float* __restrict__ x_f32,         // [2048]
    const int* __restrict__ top8_ids,        // [8]
    float* __restrict__ mid_out) {           // [8, 512]
    const int slot = blockIdx.y;
    const int exp = top8_ids[slot];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4MoeFf) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
    const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
    const uint2* wg2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r) * (kQ4D / 2));
    const uint2* wu2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 2));
    const uint8_t* sg_row = gate_up_sc + s_base + static_cast<size_t>(r) * (kQ4D / 16);
    const uint8_t* su_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 16);
    const float g_sc2 = gate_up_sc2[exp * 2 + 0];
    const float u_sc2 = gate_up_sc2[exp * 2 + 1];
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);

    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int blk = lane + it * 32;
        const uint2 gv = q4_ld_stream_u2(wg2 + blk);
        const uint2 uv = q4_ld_stream_u2(wu2 + blk);
        const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
        const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
        float bg = 0.0f, bu = 0.0f;
        {
            const float4 x0 = x4[blk * 4 + 0];
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), x0.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu), x0.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), x0.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu), x0.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), x0.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu), x0.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), x0.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu), x0.w, bu);
        }
        {
            const float4 x1 = x4[blk * 4 + 1];
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), x1.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu), x1.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), x1.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu), x1.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), x1.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu), x1.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), x1.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu), x1.w, bu);
        }
        {
            const float4 x2 = x4[blk * 4 + 2];
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), x2.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu), x2.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), x2.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu), x2.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), x2.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu), x2.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), x2.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu), x2.w, bu);
        }
        {
            const float4 x3 = x4[blk * 4 + 3];
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), x3.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu), x3.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), x3.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu), x3.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), x3.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu), x3.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), x3.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu), x3.w, bu);
        }
        ag = fmaf(bg, sg, ag);
        au = fmaf(bu, su, au);
    }
    ag = warp_sum(ag) * g_sc2;
    au = warp_sum(au) * u_sc2;
    if (lane == 0) {
        mid_out[slot * kQ4MoeFf + r] = silu_f32(ag) * au;
    }
}

// N2. Decode Top-8 NVFP4 MoE Down + Weighted Reduce + Shared Expert (Register PRMT E2M1 + Streaming u2, 0-ULP Exact).
// Grid: `(256, 1)`, Block: `256` (8 warps = 8 rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_nvfp4_down_reduce(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* __restrict__ mid_in,        // [8, 512]
    const int* __restrict__ top8_ids,        // [8]
    const float* __restrict__ top8_w,        // [8]
    const float* __restrict__ sh_out,        // [2048]
    const float* __restrict__ sh_gate,       // [1]
    float* __restrict__ branch_out) {        // [2048]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= kQ4D) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        const float w_k = top8_w[k] * down_sc2[exp];
        const uint2* wd2 = reinterpret_cast<const uint2*>(
            down_u8 + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 2));
        const uint8_t* sd_row = down_sc + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 16);
        const float4* m4 = reinterpret_cast<const float4*>(mid_in + k * kQ4MoeFf);
        const uint2 dv = q4_ld_stream_u2(wd2 + lane);
        const float sd = s_e4m3[q4_ld_u8(sd_row, static_cast<size_t>(lane))];
        float bd = 0.0f;
        {
            const float4 m0 = m4[lane * 4 + 0];
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  0) & 0xFu), m0.x, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  4) & 0xFu), m0.y, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >>  8) & 0xFu), m0.z, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 12) & 0xFu), m0.w, bd);
        }
        {
            const float4 m1 = m4[lane * 4 + 1];
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 16) & 0xFu), m1.x, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 20) & 0xFu), m1.y, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 24) & 0xFu), m1.z, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.x >> 28) & 0xFu), m1.w, bd);
        }
        {
            const float4 m2 = m4[lane * 4 + 2];
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  0) & 0xFu), m2.x, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  4) & 0xFu), m2.y, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >>  8) & 0xFu), m2.z, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 12) & 0xFu), m2.w, bd);
        }
        {
            const float4 m3 = m4[lane * 4 + 3];
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 16) & 0xFu), m3.x, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 20) & 0xFu), m3.y, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 24) & 0xFu), m3.z, bd);
            bd = fmaf(nvfp4_e2m1_prmt_f32((dv.y >> 28) & 0xFu), m3.w, bd);
        }
        const float dot = warp_sum(bd * sd);
        if (lane == 0) total = fmaf(w_k, dot, total);
    }
    if (lane == 0) {
        branch_out[r] = fmaf(sigmoid_f32(sh_gate[0]), sh_out[r], total);
    }
}

// N3. Batched Tensor Core Grouped NVFP4 MoE Up+Gate+SwiGLU (`BM=64, BN=64, BK=64`, 256 threads).
// Uses `BK=64` (`29.2 KiB` SMEM -> `2 CTAs/SM`, `64 KiB` L1 intact!), contiguous non-empty tile queue,
// `uint4` coalesced `x_bf16` loads, and register `PRMT` E2M1 decode (`0.0000` KLD delta!).
// Grid: `(8, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2]
    const uint16_t* __restrict__ x_bf16,     // [B, 2048] BF16
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;         // 0, 16, 32, 48
    const int wn = (warp & 1) * 32;          // 0, 32
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];          // 9,216 B (`64` rows x `64` bf16 = `32` u32 + `4` pad)
    __shared__ uint32_t sBg[64][36];         // 9,216 B
    __shared__ uint32_t sBu[64][36];         // 9,216 B
    __shared__ float s_e4m3[256];            // 1,024 B
    __shared__ int s_tok[64], s_slot[64];

    s_e4m3[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    __syncthreads();

    const int wr = tid >> 2;                 // 0..63
    const int wblk = tid & 3;                // 0..3
    const int gr = bn + wr;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const uint8_t* exp_w = gate_up_u8 + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
        const uint8_t* exp_s = gate_up_sc + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
        const float g_sc2 = gate_up_sc2[exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[exp * 2 + 1];

        auto unpack_blk16 = [&](size_t w_row, int blk, uint32_t* dstB) {
            const uint2 wv = q4_ld_stream_u2(
                reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4D / 2) + blk * 8));
            const float sc = s_e4m3[q4_ld_u8(exp_s, w_row * (kQ4D / 16) + static_cast<size_t>(blk))];
            dstB[0] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >>  4) & 0xFu) * sc);
            dstB[1] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 12) & 0xFu) * sc);
            dstB[2] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 20) & 0xFu) * sc);
            dstB[3] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 28) & 0xFu) * sc);
            dstB[4] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >>  4) & 0xFu) * sc);
            dstB[5] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 12) & 0xFu) * sc);
            dstB[6] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 20) & 0xFu) * sc);
            dstB[7] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 28) & 0xFu) * sc);
        };

        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
        float acc_u[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int k0 = 0; k0 < kQ4D; k0 += 64) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256; // 0..511 (`64` rows x `8` uint4)
                const int r = idx >> 3;        // 0..63
                const int c8 = idx & 7;        // 0..7 (`8` bf16 = 4 u32)
                uint4 av = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    av = reinterpret_cast<const uint4*>(
                        x_bf16 + static_cast<size_t>(s_tok[r]) * kQ4D + k0 + c8 * 8)[0];
                }
                sA[r][c8 * 4 + 0] = av.x;
                sA[r][c8 * 4 + 1] = av.y;
                sA[r][c8 * 4 + 2] = av.z;
                sA[r][c8 * 4 + 3] = av.w;
            }
            const int blk = (k0 >> 4) + wblk;
            unpack_blk16(static_cast<size_t>(gr), blk, &sBg[wr][wblk * 8]);
            unpack_blk16(static_cast<size_t>(kQ4MoeFf + gr), blk, &sBu[wr][wblk * 8]);
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k16_bf16(
                        acc_g[in][0], acc_g[in][1], acc_g[in][2], acc_g[in][3],
                        a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                    q4_mma_m16n8k16_bf16(
                        acc_u[in][0], acc_u[in][1], acc_u[in][2], acc_u[in][3],
                        a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                }
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4MoeFf;
                mid_out[o0 + c0]     = silu_f32(acc_g[in][0] * g_sc2) * (acc_u[in][0] * u_sc2);
                mid_out[o0 + c0 + 1] = silu_f32(acc_g[in][1] * g_sc2) * (acc_u[in][1] * u_sc2);
            }
            if (m1 < cnt) {
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4MoeFf;
                mid_out[o1 + c0]     = silu_f32(acc_g[in][2] * g_sc2) * (acc_u[in][2] * u_sc2);
                mid_out[o1 + c0 + 1] = silu_f32(acc_g[in][3] * g_sc2) * (acc_u[in][3] * u_sc2);
            }
        }
        __syncthreads();
    }
}

// N4. Batched Tensor Core Grouped NVFP4 MoE Down -> deterministic `[B, 8, 2048]` (`BM=64, BN=64, BK=64`).
// Contiguous non-empty tile queue, `2 CTAs/SM` (`20.25 KiB` SMEM), `0%` idle threads!
// Grid: `(32, tile_slots)`, Block: `256` (8 warps: 4 M-warps x 2 N-warps).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const uint16_t* __restrict__ mid_bf16,   // [B * 8, 512] BF16
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ branch_out) {        // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    if (ti_beg >= ti_end) return;

    const int bn = static_cast<int>(blockIdx.x) * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[64][36];          // 9,216 B
    __shared__ uint32_t sB[64][36];          // 9,216 B
    __shared__ float s_e4m3[256];
    __shared__ int s_tok[64], s_slot[64];
    __shared__ float s_w[64];

    s_e4m3[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    __syncthreads();

    const int wr = tid >> 2;                 // 0..63
    const int wblk = tid & 3;                // 0..3
    const int gr = bn + wr;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp];
        const int end = exp_offsets[exp + 1];
        const int p0 = beg + mt * 64;
        const int cnt = (end - p0 < 64) ? (end - p0) : 64;

        const uint8_t* exp_w = down_u8 + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 2);
        const uint8_t* exp_s = down_sc + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 16);
        const float d_sc2 = down_sc2[exp];

        if (tid < 64) {
            if (tid < cnt) {
                const int tk = exp_tok_idx[p0 + tid];
                const int sl = exp_slot_idx[p0 + tid];
                s_tok[tid] = tk;
                s_slot[tid] = sl;
                s_w[tid] = top8_w[tk * kQ4TopK + sl] * d_sc2;
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0; s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

        for (int k0 = 0; k0 < kQ4MoeFf; k0 += 64) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int idx = tid + s * 256;
                const int r = idx >> 3;
                const int c8 = idx & 7;
                uint4 av = {0u, 0u, 0u, 0u};
                if (r < cnt) {
                    const size_t pair_idx = static_cast<size_t>(s_tok[r]) * kQ4TopK + s_slot[r];
                    av = reinterpret_cast<const uint4*>(
                        mid_bf16 + pair_idx * kQ4MoeFf + k0 + c8 * 8)[0];
                }
                sA[r][c8 * 4 + 0] = av.x;
                sA[r][c8 * 4 + 1] = av.y;
                sA[r][c8 * 4 + 2] = av.z;
                sA[r][c8 * 4 + 3] = av.w;
            }
            const int blk = (k0 >> 4) + wblk;
            const uint2 wv = q4_ld_stream_u2(
                reinterpret_cast<const uint2*>(exp_w + static_cast<size_t>(gr) * (kQ4MoeFf / 2) + blk * 8));
            const float sc = s_e4m3[q4_ld_u8(exp_s, static_cast<size_t>(gr) * (kQ4MoeFf / 16) + static_cast<size_t>(blk))];
            sB[wr][wblk * 8 + 0] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >>  4) & 0xFu) * sc);
            sB[wr][wblk * 8 + 1] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 12) & 0xFu) * sc);
            sB[wr][wblk * 8 + 2] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 20) & 0xFu) * sc);
            sB[wr][wblk * 8 + 3] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.x >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.x >> 28) & 0xFu) * sc);
            sB[wr][wblk * 8 + 4] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  0) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >>  4) & 0xFu) * sc);
            sB[wr][wblk * 8 + 5] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >>  8) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 12) & 0xFu) * sc);
            sB[wr][wblk * 8 + 6] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 16) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 20) & 0xFu) * sc);
            sB[wr][wblk * 8 + 7] = q4_pack_bf16x2(nvfp4_e2m1_prmt_f32((wv.y >> 24) & 0xFu) * sc, nvfp4_e2m1_prmt_f32((wv.y >> 28) & 0xFu) * sc);
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int rn = wn + in * 8;
                    q4_mma_m16n8k16_bf16(
                        acc[in][0], acc[in][1], acc[in][2], acc[in][3],
                        a0, a1, a2, a3, sB[rn + gid][ko + tid4], sB[rn + gid][ko + tid4 + 4]);
                }
            }
            __syncthreads();
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int c0 = bn + wn + in * 8 + tid4 * 2;
            if (m0 < cnt) {
                const float w0 = s_w[m0];
                const size_t o0 = (static_cast<size_t>(s_tok[m0]) * kQ4TopK + s_slot[m0]) * kQ4D;
                branch_out[o0 + c0]     = w0 * acc[in][0];
                branch_out[o0 + c0 + 1] = w0 * acc[in][1];
            }
            if (m1 < cnt) {
                const float w1 = s_w[m1];
                const size_t o1 = (static_cast<size_t>(s_tok[m1]) * kQ4TopK + s_slot[m1]) * kQ4D;
                branch_out[o1 + c0]     = w1 * acc[in][2];
                branch_out[o1 + c0 + 1] = w1 * acc[in][3];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Phase 6 (v2.5.4 / Issue #495): QSA Sparse Indexer (`indexer_budget = 2048`)
// & SM120 `<= 100 KiB` SMEM Deterministic Graph-Safe Radix Top-512 Selector
// ============================================================================
// Qwen4 QSA Indexer (`index_qk_proj [640, 2048]`, `q_layernorm [128]`, `k_layernorm [128]`,
// `indexer_compress_ratio = 4`, `indexer_budget = 2048` = `512` 4-token blocks):
//   - Avoids `sglang#55251` (`128 KiB` SMEM crash on `sm_120`): uses `33,872 B` (`33.08 KiB`
//     << `100 KiB` `kSm120MaxSmemPerSmBytes`, inside the `64 KiB` carveout!)
//   - 100% CUDA Graph capturable (`step_meta[1]` device-resident)
//   - `0-ULP` deterministic smallest-index tie-breaking with strictly ascending block output!

// Q1. Single-Token QSA Indexer Prep + 4-Token Block Pooling (CUDA-Graph Safe).
// Grid: `(5, 1)` (`0..3` = 4 `idx_q` heads, `4` = `idx_raw_k` ring + 4-token pooled `idx_block_k`), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_qsa_idx_prep_decode(
    const float* __restrict__ idx_proj_640,   // [640] = [4 x 128 Q, 128 raw_K]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const int* __restrict__ step_meta,        // step_meta[1] = pos
    int zero_centered,
    float* __restrict__ idx_q_out,            // [4, 128] F32
    float* __restrict__ idx_raw_k_ring,       // [4, 128] F32 ring buffer (`2 KiB`)
    uint16_t* __restrict__ idx_block_k_fp16) {// [max_ctx / 4, 128] FP16
    const int pos = step_meta[1];
    const int blk = blockIdx.x;
    const int d = threadIdx.x;                // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
        const float qv = idx_proj_640[blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_out[blk * 128 + d] = out;
    } else {
        const float rk = idx_proj_640[512 + d];
        idx_raw_k_ring[(pos & 3) * 128 + d] = rk;
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int g_start = pos - 3;
            const float pooled = 0.25f * (
                idx_raw_k_ring[0 * 128 + d] +
                idx_raw_k_ring[1 * 128 + d] +
                idx_raw_k_ring[2 * 128 + d] +
                rk);
            const float sq = warp_sum(pooled * pooled);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
            const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
            s_vec[d] = pooled * inv * gw;
            __syncthreads();
            float out = s_vec[d];
            if (d < kQ4RopeD) {
                const int pair = d & 31;
                float s, c;
                ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[pair], &s, &c);
                const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
                out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            idx_block_k_fp16[static_cast<size_t>(b_idx) * 128u + d] = f32_to_f16(out);
        }
    }
}

// Q2. Batched Prefill QSA Indexer Prep + Race-Free 4-Token Block Pooling (`Grid (5, B)`, Block `128`)
// + Ring Commit (`q4_pf_qsa_idx_ring_commit`, `Grid (1, 1)`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_idx_prep(
    const float* __restrict__ idx_proj,       // [B, 640]
    const uint16_t* __restrict__ iq_norm_w,   // [128] BF16
    const uint16_t* __restrict__ ik_norm_w,   // [128] BF16
    const float* __restrict__ inv_freq32,     // [32]
    const float* __restrict__ idx_raw_k_ring, // [4, 128] read-only prior history
    int start_pos,
    int zero_centered,
    uint16_t* __restrict__ idx_q_fp16,        // [B, 4, 128] FP16
    uint16_t* __restrict__ idx_block_k_fp16) {// [max_ctx / 4, 128] FP16
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = start_pos + t;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float s_vec[128], s_red[4];

    if (blk < 4) {
        const float qv = idx_proj[static_cast<size_t>(t) * 640u + blk * 128 + d];
        const float sq = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(iq_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = qv * inv * gw;
        __syncthreads();
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_reduced(static_cast<float>(pos) * inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_q_fp16[(static_cast<size_t>(t) * 4u + blk) * 128u + d] = f32_to_f16(out);
    } else if ((pos & 3) == 3) {
        auto get_rk = [&](int lag) -> float {
            return (t >= lag)
                ? idx_proj[static_cast<size_t>(t - lag) * 640u + 512 + d]
                : idx_raw_k_ring[((pos - lag) & 3) * 128 + d];
        };
        const float pooled = 0.25f * (get_rk(3) + get_rk(2) + get_rk(1) + get_rk(0));
        const float sq = warp_sum(pooled * pooled);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        const float inv = ptx_rsqrt_nr((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(ik_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_vec[d] = pooled * inv * gw;
        __syncthreads();
        const int g_start = pos - 3;
        float out = s_vec[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            float s, c;
            ptx_sincos_reduced(static_cast<float>(g_start) * inv_freq32[pair], &s, &c);
            const float x0 = s_vec[pair], x1 = s_vec[pair + 32];
            out = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        idx_block_k_fp16[static_cast<size_t>(pos >> 2) * 128u + d] = f32_to_f16(out);
    }
}

extern "C" __global__ void q4_pf_qsa_idx_ring_commit(
    const float* __restrict__ idx_proj,       // [B, 640]
    float* __restrict__ idx_raw_k_ring,       // [4, 128]
    int start_pos,
    int B) {
    const int d = threadIdx.x;
    const int t0 = (B > 4) ? (B - 4) : 0;
    for (int t = t0; t < B; ++t) {
        idx_raw_k_ring[((start_pos + t) & 3) * 128 + d] =
            idx_proj[static_cast<size_t>(t) * 640u + 512 + d];
    }
}

// Q3. CUDA-Graph Safe Grid-Stride Decode Block Scorer (`Grid (min(ceil(max_blocks / 8), 256), 1)`, Block `256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_score_blocks_decode(
    const float* __restrict__ idx_q_4x128,        // [4, 128] F32
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    const int* __restrict__ step_meta,            // seq_len = step_meta[1] + 1
    float* __restrict__ block_scores) {           // [max_blocks]
    const int n_blocks = (step_meta[1] + 1) >> 2;
    if (n_blocks <= 512) return;

    __shared__ float4 s_q[4][32];
    if (threadIdx.x < 128) {
        s_q[threadIdx.x >> 5][threadIdx.x & 31] = reinterpret_cast<const float4*>(idx_q_4x128)[threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int blk = blockIdx.x * 8 + warp; blk < n_blocks; blk += gridDim.x * 8) {
        const uint2 kv2 = reinterpret_cast<const uint2*>(idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[lane];
        const float k0 = f16_to_f32(kv2.x & 0xFFFFu);
        const float k1 = f16_to_f32(kv2.x >> 16);
        const float k2 = f16_to_f32(kv2.y & 0xFFFFu);
        const float k3 = f16_to_f32(kv2.y >> 16);

        float tot = 0.0f;
        #pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float4 qv = s_q[ih][lane];
            const float d = warp_sum(fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3))));
            tot += fmaxf(d, 0.0f);
        }
        if (lane == 0) {
            block_scores[blk] = tot * 0.08838834764831845f; // * 1/sqrt(128)
        }
    }
}

// Q4. Batched FP16 Tensor Core `m16n8k16` QSA Block Scorer (`Grid (ceil(max_blocks / 32), ceil(B / 4))`, Block `128`).
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_qsa_score_blocks_tc(
    const uint16_t* __restrict__ idx_q_fp16,      // [B, 4, 128] FP16
    const uint16_t* __restrict__ idx_block_k_fp16,// [max_blocks, 128] FP16
    int start_pos,
    int B,
    int mask_stride,
    float* __restrict__ block_scores_batch) {     // [B, mask_stride]
    const int q_base = blockIdx.y * 4;
    const int blk_base = blockIdx.x * 32;
    const int max_q_pos = start_pos + ((q_base + 3 < B) ? (q_base + 3) : (B - 1));
    const int max_n_blocks = (max_q_pos + 1) >> 2;
    if (max_n_blocks <= 512 || blk_base >= max_n_blocks) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ uint32_t sA[16][68];               // 4,352 B
    __shared__ uint32_t sB[32][68];               // 8,704 B (`12.75 KiB` total SMEM!)

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int idx = tid + s * 128;            // 0..1023
        const int r = idx >> 6;                   // 0..15
        const int kp = idx & 63;                  // 0..63 (`f16x2`)
        const int q_local = r & 3;
        const int ih = ((r >> 3) << 1) | ((r >> 2) & 1);
        const int qt = q_base + q_local;
        sA[r][kp] = (qt < B)
            ? reinterpret_cast<const uint32_t*>(idx_q_fp16 + (static_cast<size_t>(qt) * 4u + ih) * 128u)[kp]
            : 0u;
    }
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int idx = tid + s * 128;            // 0..2047
        const int c = idx >> 6;                   // 0..31
        const int kp = idx & 63;                  // 0..63
        const int blk = blk_base + c;
        sB[c][kp] = (blk < max_n_blocks)
            ? reinterpret_cast<const uint32_t*>(idx_block_k_fp16 + static_cast<size_t>(blk) * 128u)[kp]
            : 0u;
    }
    __syncthreads();

    const int ar = lane >> 2;
    const int br = warp * 8 + (lane >> 2);
    const int kp_off = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 8 + kp_off;
        q4_mma_m16n8k16_f16(
            acc[0], acc[1], acc[2], acc[3],
            sA[ar][k0], sA[ar + 8][k0], sA[ar][k0 + 4], sA[ar + 8][k0 + 4],
            sB[br][k0], sB[br][k0 + 4]);
    }
    float s0 = fmaxf(acc[0], 0.0f) + fmaxf(acc[2], 0.0f);
    float s1 = fmaxf(acc[1], 0.0f) + fmaxf(acc[3], 0.0f);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
    if (lane < 16) {
        const int qt = q_base + (lane >> 2);
        if (qt < B) {
            const int nb_q = (start_pos + qt + 1) >> 2;
            if (nb_q > 512) {
                const int b0 = blk_base + warp * 8 + (lane & 3) * 2;
                float* dst = block_scores_batch + static_cast<size_t>(qt) * static_cast<size_t>(mask_stride);
                if (b0 < nb_q) dst[b0] = s0 * 0.08838834764831845f;
                if (b0 + 1 < nb_q) dst[b0 + 1] = s1 * 0.08838834764831845f;
            }
        }
    }
}

// Q5. SM120-Verified Deterministic Radix Top-512 Compact Selector (`33,872 B = 33.08 KiB <= 100 KiB` SMEM!).
// Works identically for Decode (`Grid (1, 1)`, `step_meta != nullptr`) and Batched Prefill (`Grid (1, B)`, `step_meta == nullptr`).
// Produces strictly ascending `sel_blocks[0 .. min(n_blocks, 512) - 1]` with `0-ULP` smallest-index tie-breaking!
constexpr int kQ4RadixSmemCap = 8192; // 32,768 B (`32K` tokens cached in SMEM; streaming fallback up to `1M`!)
extern "C" __global__ void __launch_bounds__(256, 1) q4_qsa_select_top512_radix(
    const float* __restrict__ scores_batch,       // [B_or_1, mask_stride]
    const int* __restrict__ step_meta,            // if non-null: pos = step_meta[1]; else pos = start_pos + blockIdx.y
    int start_pos,
    int mask_stride,
    int32_t* __restrict__ sel_blocks_batch) {     // [B_or_1, 512]
    __shared__ uint32_t smem_u[kQ4RadixSmemCap];  // 32,768 B
    __shared__ uint32_t hist[256];                //  1,024 B
    __shared__ int s_w_eq[8];                     //     32 B
    __shared__ int s_w_gt[8];                     //     32 B
    __shared__ uint32_t s_prefix, s_mask;         //      8 B
    __shared__ int s_k_rem, s_done;               //      8 B -> Total = 33,872 B <= 102,400 B (`kSm120MaxSmemPerSmBytes`)!

    const int b_tok = blockIdx.y;
    const int pos = (step_meta != nullptr) ? step_meta[1] : (start_pos + b_tok);
    const int n_blocks = (pos + 1) >> 2;
    const float* scores = scores_batch + static_cast<size_t>(b_tok) * static_cast<size_t>(mask_stride);
    int32_t* out_sel = sel_blocks_batch + static_cast<size_t>(b_tok) * 512u;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (n_blocks <= 512) {
        for (int i = tid; i < n_blocks; i += 256) {
            out_sel[i] = i;
        }
        return;
    }

    const bool cache_smem = (n_blocks <= kQ4RadixSmemCap);
    hist[tid] = 0u;
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = 512;
        s_done = 0;
    }
    __syncthreads();

    if (cache_smem) {
        for (int base = 0; base < n_blocks; base += 256) {
            const int i = base + tid;
            const bool valid = (i < n_blocks);
            const uint32_t u = valid ? q4_float_to_ord_u32(scores[i]) : 0u;
            if (valid) smem_u[i] = u;
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t bin = u >> 24;
                const uint32_t peers = __match_any_sync(active, bin);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = 512;
            uint32_t chosen = 0u;
            int chosen_cnt = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(hist[bin]);
                if (c >= rem) { chosen = static_cast<uint32_t>(bin); chosen_cnt = c; break; }
                rem -= c;
            }
            s_prefix = chosen << 24;
            s_mask = 0xFF000000u;
            s_k_rem = rem;
            if (chosen_cnt == rem) s_done = 1;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? smem_u[i] : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (active == 0u) continue;
                if (match) {
                    const uint32_t bin = (u >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_k_rem;
                uint32_t chosen = 0u;
                int chosen_cnt = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    const int c = static_cast<int>(hist[bin]);
                    if (c >= rem) { chosen = static_cast<uint32_t>(bin); chosen_cnt = c; break; }
                    rem -= c;
                }
                s_prefix = pref | (chosen << shift);
                s_mask = msk | (0xFFu << shift);
                s_k_rem = rem;
                if (chosen_cnt == rem) s_done = 1;
            }
            __syncthreads();
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            if (s_done) break;
            const int shift = 24 - pass * 8;
            if (pass > 0) { hist[tid] = 0u; __syncthreads(); }
            const uint32_t pref = s_prefix;
            const uint32_t msk = s_mask;
            for (int base = 0; base < n_blocks; base += 256) {
                const int i = base + tid;
                const uint32_t u = (i < n_blocks) ? q4_float_to_ord_u32(scores[i]) : 0u;
                const bool match = (i < n_blocks) && ((u & msk) == pref);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const uint32_t bin = (u >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active, bin);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_k_rem;
                uint32_t chosen = 0u;
                int chosen_cnt = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    const int c = static_cast<int>(hist[bin]);
                    if (c >= rem) { chosen = static_cast<uint32_t>(bin); chosen_cnt = c; break; }
                    rem -= c;
                }
                s_prefix = pref | (chosen << shift);
                s_mask = msk | (0xFFu << shift);
                s_k_rem = rem;
                if (chosen_cnt == rem) s_done = 1;
            }
            __syncthreads();
        }
    }

    const uint32_t thr_u = s_prefix;
    const uint32_t final_mask = s_mask;
    const int k_rem = s_k_rem;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    int out_cursor = 0;
    int eq_consumed = 0;
    for (int base = 0; base < n_blocks; base += 256) {
        const int i = base + tid;
        const uint32_t raw_u = (i < n_blocks)
            ? (cache_smem ? smem_u[i] : q4_float_to_ord_u32(scores[i]))
            : 0u;
        const uint32_t u = raw_u & final_mask;
        const bool is_gt = (i < n_blocks) && (u > thr_u);
        const bool is_eq = (i < n_blocks) && (u == thr_u);
        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t gt_ballot = __ballot_sync(0xffffffffu, is_gt);
        const int eq_w_prefix = __popc(eq_ballot & lane_mask_lt);
        const int gt_w_prefix = __popc(gt_ballot & lane_mask_lt);
        if (lane == 0) {
            s_w_eq[warp_id] = __popc(eq_ballot);
            s_w_gt[warp_id] = __popc(gt_ballot);
        }
        __syncthreads();

        int eq_before_warp = eq_consumed;
        int taken_before_warp = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) {
                const int weq = s_w_eq[w];
                const int wgt = s_w_gt[w];
                const int rem_for_w = k_rem - eq_before_warp;
                const int eq_take_w = (rem_for_w > 0) ? ((rem_for_w < weq) ? rem_for_w : weq) : 0;
                taken_before_warp += wgt + eq_take_w;
                eq_before_warp += weq;
            }
        }
        int total_eq_chunk = 0, total_gt_chunk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_eq_chunk += s_w_eq[w];
            total_gt_chunk += s_w_gt[w];
        }
        const int rem_chunk = k_rem - eq_consumed;
        const int eq_taken_chunk = (rem_chunk > 0)
            ? ((rem_chunk < total_eq_chunk) ? rem_chunk : total_eq_chunk)
            : 0;
        const bool take_eq = is_eq && ((eq_before_warp + eq_w_prefix) < k_rem);
        if (is_gt || take_eq) {
            const int rem_this_w = k_rem - eq_before_warp;
            const int eq_before_lane = is_gt
                ? ((rem_this_w > 0) ? ((rem_this_w < eq_w_prefix) ? rem_this_w : eq_w_prefix) : 0)
                : eq_w_prefix;
            out_sel[out_cursor + taken_before_warp + gt_w_prefix + eq_before_lane] = i;
        }
        out_cursor += total_gt_chunk + eq_taken_chunk;
        eq_consumed += total_eq_chunk;
        __syncthreads();
    }
}

// ============================================================================
// Phase 6 (v2.6.0 / #495): `B <= 16` `0-ULP` Weight-Sharing & Expert-Grouped
// Speculative Verification Suite (DFlash2 + Adaptive Prose Fallback)
// ============================================================================

// V1. 2-Row Register-Tiled High-Occupancy (`__launch_bounds__(256, 4)` -> `<= 64` regs, `32+ warps/SM`, `0 B` SMEM -> `120 KiB` L1!)
// Weight-Sharing BF16 GEMV (`0-ULP == q4_bf16_gemv`, `STACK: 0`, full GDDR7 MLP on `lm_head` & dense projections).
// Grid: `(ceil(rows / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_bf16_gemv_b8(
    const uint16_t* __restrict__ w_bf16, // [rows, cols]
    const float* __restrict__ x,         // [B, cols]
    float* __restrict__ y,               // [B, rows]
    int rows,
    int cols,
    int B,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r0 >= rows || cnt <= 0) return;

    const uint4* wp0 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0) * cols);
    const uint4* wp1 = (r0 + 1 < rows) ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r0 + 1) * cols) : wp0;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + lane * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < n8; i += 32, xp += 64) {
        const uint4 w0 = q4_ld_stream_u4(wp0 + i);
        const uint4 w1 = q4_ld_stream_u4(wp1 + i);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const float4 a = xp[u * s4];
                const float4 b = xp[u * s4 + 1];
                acc0[u] = fmaf(bf16_to_f32(w0.x & 0xFFFFu), a.x, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.x >> 16),     a.y, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.y & 0xFFFFu), a.z, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.y >> 16),     a.w, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.z & 0xFFFFu), b.x, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.z >> 16),     b.y, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.w & 0xFFFFu), b.z, acc0[u]);
                acc0[u] = fmaf(bf16_to_f32(w0.w >> 16),     b.w, acc0[u]);

                acc1[u] = fmaf(bf16_to_f32(w1.x & 0xFFFFu), a.x, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.x >> 16),     a.y, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.y & 0xFFFFu), a.z, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.y >> 16),     a.w, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.z & 0xFFFFu), b.x, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.z >> 16),     b.y, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.w & 0xFFFFu), b.z, acc1[u]);
                acc1[u] = fmaf(bf16_to_f32(w1.w >> 16),     b.w, acc1[u]);
            }
        }
    }
    auto fin = [&](float v) -> float {
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float s0 = warp_sum(acc0[u]);
            const float s1 = warp_sum(acc1[u]);
            if (lane == 0) {
                y[static_cast<size_t>(b0 + u) * rows + r0] = fin(s0);
                if (r0 + 1 < rows) y[static_cast<size_t>(b0 + u) * rows + r0 + 1] = fin(s1);
            }
        }
    }
}

// V2. 256-Thread Split-K Small-Rows BF16 GEMV (`0-ULP == q4_bf16_gemv_small`, `STACK: 0`).
// Grid: `(rows, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_bf16_gemv_small_b8(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int B,
    int post_op) {
    const int r = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const int tid = threadIdx.x;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols) + tid;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n8; i += 256, w_ptr += 256, xp += 512) {
        const uint4 wv = q4_ld_stream_u4(w_ptr);
        {
            const float f0 = bf16_to_f32(wv.x & 0xFFFFu), f1 = bf16_to_f32(wv.x >> 16);
            const float f2 = bf16_to_f32(wv.y & 0xFFFFu), f3 = bf16_to_f32(wv.y >> 16);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4 a = xp[u * s4];
                    acc[u] = fmaf(f0, a.x, acc[u]); acc[u] = fmaf(f1, a.y, acc[u]);
                    acc[u] = fmaf(f2, a.z, acc[u]); acc[u] = fmaf(f3, a.w, acc[u]);
                }
            }
        }
        {
            const float f0 = bf16_to_f32(wv.z & 0xFFFFu), f1 = bf16_to_f32(wv.z >> 16);
            const float f2 = bf16_to_f32(wv.w & 0xFFFFu), f3 = bf16_to_f32(wv.w >> 16);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < cnt) {
                    const float4 b = xp[u * s4 + 1];
                    acc[u] = fmaf(f0, b.x, acc[u]); acc[u] = fmaf(f1, b.y, acc[u]);
                    acc[u] = fmaf(f2, b.z, acc[u]); acc[u] = fmaf(f3, b.w, acc[u]);
                }
            }
        }
    }

    __shared__ float s_w[8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float v = warp_sum(acc[u]);
            if ((tid & 31) == 0) s_w[u][w] = v;
        }
    }
    __syncthreads();
    if (tid < cnt) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[tid][i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[static_cast<size_t>(b0 + tid) * rows + r] = tot;
    }
}

// V3. Fused Dual Small-Rows BF16 GEMV for `B` tokens (`0-ULP == q4_bf16_gemv_small_pair`, `STACK: 0`).
// Eliminates 160 launches per verify window (`mix_down+block_inj`, `in_proj_a+b`, `k+v`, `router+sh_gate`).
// Grid: `(rows_a + rows_b, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_bf16_gemv_small_pair_b8(
    const uint16_t* __restrict__ wa_bf16,
    const uint16_t* __restrict__ wb_bf16,
    const float* __restrict__ x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int rows_a,
    int rows_b,
    int cols,
    int B,
    int post_op_a,
    int post_op_b) {
    const int idx = static_cast<int>(blockIdx.x);
    const bool is_b = (idx >= rows_a);
    const int r = is_b ? (idx - rows_a) : idx;
    const int rows = is_b ? rows_b : rows_a;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const uint16_t* w_bf16 = is_b ? wb_bf16 : wa_bf16;
    float* y = is_b ? yb : ya;
    const int post_op = is_b ? post_op_b : post_op_a;
    const int tid = threadIdx.x;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols) + tid;
    const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(b0) * cols) + tid * 2;
    const int s4 = cols >> 2;
    const int n8 = cols >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (cnt == 8) {
        for (int i = tid; i < n8; i += 256, w_ptr += 256, xp += 512) {
            const uint4 wv = q4_ld_stream_u4(w_ptr);
            {
                const float f0 = bf16_to_f32(wv.x & 0xFFFFu), f1 = bf16_to_f32(wv.x >> 16);
                const float f2 = bf16_to_f32(wv.y & 0xFFFFu), f3 = bf16_to_f32(wv.y >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 a = xp[u * s4];
                    acc[u] = fmaf(f0, a.x, acc[u]); acc[u] = fmaf(f1, a.y, acc[u]);
                    acc[u] = fmaf(f2, a.z, acc[u]); acc[u] = fmaf(f3, a.w, acc[u]);
                }
            }
            {
                const float f0 = bf16_to_f32(wv.z & 0xFFFFu), f1 = bf16_to_f32(wv.z >> 16);
                const float f2 = bf16_to_f32(wv.w & 0xFFFFu), f3 = bf16_to_f32(wv.w >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 b = xp[u * s4 + 1];
                    acc[u] = fmaf(f0, b.x, acc[u]); acc[u] = fmaf(f1, b.y, acc[u]);
                    acc[u] = fmaf(f2, b.z, acc[u]); acc[u] = fmaf(f3, b.w, acc[u]);
                }
            }
        }
    } else {
        for (int i = tid; i < n8; i += 256, w_ptr += 256, xp += 512) {
            const uint4 wv = q4_ld_stream_u4(w_ptr);
            {
                const float f0 = bf16_to_f32(wv.x & 0xFFFFu), f1 = bf16_to_f32(wv.x >> 16);
                const float f2 = bf16_to_f32(wv.y & 0xFFFFu), f3 = bf16_to_f32(wv.y >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const float4 a = xp[u * s4];
                        acc[u] = fmaf(f0, a.x, acc[u]); acc[u] = fmaf(f1, a.y, acc[u]);
                        acc[u] = fmaf(f2, a.z, acc[u]); acc[u] = fmaf(f3, a.w, acc[u]);
                    }
                }
            }
            {
                const float f0 = bf16_to_f32(wv.z & 0xFFFFu), f1 = bf16_to_f32(wv.z >> 16);
                const float f2 = bf16_to_f32(wv.w & 0xFFFFu), f3 = bf16_to_f32(wv.w >> 16);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < cnt) {
                        const float4 b = xp[u * s4 + 1];
                        acc[u] = fmaf(f0, b.x, acc[u]); acc[u] = fmaf(f1, b.y, acc[u]);
                        acc[u] = fmaf(f2, b.z, acc[u]); acc[u] = fmaf(f3, b.w, acc[u]);
                    }
                }
            }
        }
    }

    __shared__ float s_w[8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float v = warp_sum(acc[u]);
            if ((tid & 31) == 0) s_w[u][w] = v;
        }
    }
    __syncthreads();
    if (tid < cnt) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[tid][i];
        if (post_op == 1) tot = silu_f32(tot * 0.25f);
        else if (post_op == 2) tot = sigmoid_f32(tot);
        y[static_cast<size_t>(b0 + tid) * rows + r] = tot;
    }
}

// V4. Fused Shared-Expert Gate+Up+SwiGLU BF16 GEMV for `B` tokens (`0-ULP == q4_shared_gate_up_swiglu`).
// Eliminates 80 launches per verify window (`40 up_proj + 40 shared_swiglu`).
// Grid: `(rows, ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_shared_gate_up_swiglu_b8(
    const uint16_t* __restrict__ wg_bf16,
    const uint16_t* __restrict__ wu_bf16,
    const float* __restrict__ x,
    float* __restrict__ mid_out,
    int rows,
    int cols,
    int B) {
    const int r = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r >= rows || cnt <= 0) return;

    const int tid = threadIdx.x;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_bf16 + static_cast<size_t>(r) * cols);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_bf16 + static_cast<size_t>(r) * cols);
    const float* x_base = x + static_cast<size_t>(b0) * cols;
    const int n8 = cols >> 3;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n8; i += 256) {
        const uint4 gv = q4_ld_stream_u4(wg4 + i);
        const uint4 uv = q4_ld_stream_u4(wu4 + i);
        const float g0 = bf16_to_f32(gv.x & 0xFFFFu), g1 = bf16_to_f32(gv.x >> 16);
        const float g2 = bf16_to_f32(gv.y & 0xFFFFu), g3 = bf16_to_f32(gv.y >> 16);
        const float g4 = bf16_to_f32(gv.z & 0xFFFFu), g5 = bf16_to_f32(gv.z >> 16);
        const float g6 = bf16_to_f32(gv.w & 0xFFFFu), g7 = bf16_to_f32(gv.w >> 16);
        const float u0 = bf16_to_f32(uv.x & 0xFFFFu), u1 = bf16_to_f32(uv.x >> 16);
        const float u2 = bf16_to_f32(uv.y & 0xFFFFu), u3 = bf16_to_f32(uv.y >> 16);
        const float u4 = bf16_to_f32(uv.z & 0xFFFFu), u5 = bf16_to_f32(uv.z >> 16);
        const float u6 = bf16_to_f32(uv.w & 0xFFFFu), u7 = bf16_to_f32(uv.w >> 16);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const float4* xu = reinterpret_cast<const float4*>(x_base + static_cast<size_t>(u) * cols);
                const float4 a = xu[i * 2 + 0], b = xu[i * 2 + 1];
                ag[u] = fmaf(g0, a.x, ag[u]); au[u] = fmaf(u0, a.x, au[u]);
                ag[u] = fmaf(g1, a.y, ag[u]); au[u] = fmaf(u1, a.y, au[u]);
                ag[u] = fmaf(g2, a.z, ag[u]); au[u] = fmaf(u2, a.z, au[u]);
                ag[u] = fmaf(g3, a.w, ag[u]); au[u] = fmaf(u3, a.w, au[u]);
                ag[u] = fmaf(g4, b.x, ag[u]); au[u] = fmaf(u4, b.x, au[u]);
                ag[u] = fmaf(g5, b.y, ag[u]); au[u] = fmaf(u5, b.y, au[u]);
                ag[u] = fmaf(g6, b.z, ag[u]); au[u] = fmaf(u6, b.z, au[u]);
                ag[u] = fmaf(g7, b.w, ag[u]); au[u] = fmaf(u7, b.w, au[u]);
            }
        }
    }

    __shared__ float sg[8][8], su[8][8];
    const int w = tid >> 5;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float vg = warp_sum(ag[u]);
            const float vu = warp_sum(au[u]);
            if ((tid & 31) == 0) { sg[u][w] = vg; su[u][w] = vu; }
        }
    }
    __syncthreads();
    if (tid < cnt) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { tg += sg[tid][i]; tu += su[tid][i]; }
        mid_out[static_cast<size_t>(b0 + tid) * rows + r] = silu_f32(tg) * tu;
    }
}

// V5. 2-Row Register-Tiled High-Occupancy (`__launch_bounds__(256, 4)` -> `<= 64` regs, `32+ warps/SM`, `0 B` SMEM -> `120 KiB` L1!)
// Weight-Sharing Q8 GEMV (`0-ULP == q4_q8_gemv`, `STACK: 0`, consumes cached `q4_pf_q8_quant_act`).
// Grid: `(ceil(rows / 16), ceil(B / 8))`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_q8_gemv_b8(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const int32_t* __restrict__ x_q_i32, // [B, cols / 4]
    const float* __restrict__ x_sc,      // [B, cols / 128]
    float* __restrict__ y,               // [B, rows]
    int rows,
    int cols,
    int B,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int b0 = static_cast<int>(blockIdx.y) * 8;
    const int cnt = (B - b0 < 8) ? (B - b0) : 8;
    if (r0 >= rows || cnt <= 0) return;

    const uint4* wp0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * cols);
    const uint4* wp1 = (r0 + 1 < rows) ? reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0 + 1) * cols) : wp0;
    const int n16 = cols >> 4;
    const int n_cb = cols >> 7;
    const int q_stride = cols >> 2;

    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < n16; i += 32) {
        const uint4 w0 = q4_ld_stream_u4(wp0 + i);
        const uint4 w1 = q4_ld_stream_u4(wp1 + i);
        const int g = i >> 3;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < cnt) {
                const uint4 xv = reinterpret_cast<const uint4*>(
                    x_q_i32 + static_cast<size_t>(b0 + u) * q_stride)[i];
                const float xs = x_sc[static_cast<size_t>(b0 + u) * n_cb + g];
                int32_t d0 = __dp4a(static_cast<int32_t>(w0.x), static_cast<int32_t>(xv.x), 0);
                d0 = __dp4a(static_cast<int32_t>(w0.y), static_cast<int32_t>(xv.y), d0);
                d0 = __dp4a(static_cast<int32_t>(w0.z), static_cast<int32_t>(xv.z), d0);
                d0 = __dp4a(static_cast<int32_t>(w0.w), static_cast<int32_t>(xv.w), d0);
                int32_t d1 = __dp4a(static_cast<int32_t>(w1.x), static_cast<int32_t>(xv.x), 0);
                d1 = __dp4a(static_cast<int32_t>(w1.y), static_cast<int32_t>(xv.y), d1);
                d1 = __dp4a(static_cast<int32_t>(w1.z), static_cast<int32_t>(xv.z), d1);
                d1 = __dp4a(static_cast<int32_t>(w1.w), static_cast<int32_t>(xv.w), d1);
                acc0[u] = fmaf(static_cast<float>(d0), xs, acc0[u]);
                acc1[u] = fmaf(static_cast<float>(d1), xs, acc1[u]);
            }
        }
    }
    auto fin = [&](float v, float sc) -> float {
        v *= sc;
        if (post_op == 1) return silu_f32(v * 0.25f);
        if (post_op == 2) return sigmoid_f32(v);
        return v;
    };
    const float sc0 = row_scales[r0];
    const float sc1 = (r0 + 1 < rows) ? row_scales[r0 + 1] : 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < cnt) {
            const float s0 = warp_sum(acc0[u]);
            const float s1 = warp_sum(acc1[u]);
            if (lane == 0) {
                y[static_cast<size_t>(b0 + u) * rows + r0] = fin(s0, sc0);
                if (r0 + 1 < rows) y[static_cast<size_t>(b0 + u) * rows + r0 + 1] = fin(s1, sc1);
            }
        }
    }
}

// V6a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — Official FP8 (`0-ULP == q4_moe_fp8_up_swiglu`).
// Hardware `cvt.rn.f16x2.e4m3x2` + hoisted `x` pointers + dedicated `cnt == 1` (`72%`) & `cnt == 2` (`22%`) fast-paths!
// Reads each active expert's weights ONCE across up to 8 routed tokens (`Grid: (64, tile_slots)`, Block: `256`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_fp8_up_grouped(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,     // [258 + total_tiles]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    auto dot16 = [&](const uint4& g, const uint4& u, const float4* x4, int i, float& pg, float& pu) {
        float g0, g1, g2, g3, u0, u1, u2, u3;
        pg = 0.0f; pu = 0.0f;
        {
            const float4 xv = x4[i * 4 + 0];
            fp8x4_e4m3_to_f32x4(g.x, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.x, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 1];
            fp8x4_e4m3_to_f32x4(g.y, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.y, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 2];
            fp8x4_e4m3_to_f32x4(g.z, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.z, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 3];
            fp8x4_e4m3_to_f32x4(g.w, g0, g1, g2, g3); fp8x4_e4m3_to_f32x4(u.w, u0, u1, u2, u3);
            pg = fmaf(g0, xv.x, pg); pu = fmaf(u0, xv.x, pu);
            pg = fmaf(g1, xv.y, pg); pu = fmaf(u1, xv.y, pu);
            pg = fmaf(g2, xv.z, pg); pu = fmaf(u2, xv.z, pu);
            pg = fmaf(g3, xv.w, pg); pu = fmaf(u3, xv.w, pu);
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
        const uint4* wg4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(r) * kQ4D);
        const uint4* wu4 = reinterpret_cast<const uint4*>(gate_up_fp8 + base + static_cast<size_t>(kQ4MoeFf + r) * kQ4D);
        const float* sc_g = gate_up_sc + (static_cast<size_t>(exp) * 8u + (r >> 7)) * 16u;
        const float* sc_u = gate_up_sc + (static_cast<size_t>(exp) * 8u + 4u + (r >> 7)) * 16u;

        if (end - beg == 1) {
            const int tok0 = exp_tok_idx[beg];
            const int sl0  = exp_slot_idx[beg];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int i0 = lane + it * 64;
                const int i1 = i0 + 32;
                const uint4 g0 = q4_ld_stream_u4(wg4 + i0), u0 = q4_ld_stream_u4(wu4 + i0);
                const uint4 g1 = q4_ld_stream_u4(wg4 + i1), u1 = q4_ld_stream_u4(wu4 + i1);
                float pg, pu;
                dot16(g0, u0, x4_0, i0, pg, pu);
                ag0 = fmaf(pg, sc_g[i0 >> 3], ag0); au0 = fmaf(pu, sc_u[i0 >> 3], au0);
                dot16(g1, u1, x4_0, i1, pg, pu);
                ag0 = fmaf(pg, sc_g[i1 >> 3], ag0); au0 = fmaf(pu, sc_u[i1 >> 3], au0);
            }
            const float sg_tot = warp_sum(ag0);
            const float su_tot = warp_sum(au0);
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(sg_tot) * su_tot;
            }
            continue;
        }
        if (end - beg == 2) {
            const int tok0 = exp_tok_idx[beg], tok1 = exp_tok_idx[beg + 1];
            const int sl0  = exp_slot_idx[beg], sl1 = exp_slot_idx[beg + 1];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            const float4* x4_1 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok1) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = lane + it * 32;
                const float sg = sc_g[i >> 3], su = sc_u[i >> 3];
                const uint4 g = q4_ld_stream_u4(wg4 + i), u = q4_ld_stream_u4(wu4 + i);
                float pg, pu;
                dot16(g, u, x4_0, i, pg, pu);
                ag0 = fmaf(pg, sg, ag0); au0 = fmaf(pu, su, au0);
                dot16(g, u, x4_1, i, pg, pu);
                ag1 = fmaf(pg, sg, ag1); au1 = fmaf(pu, su, au1);
            }
            const float sg0 = warp_sum(ag0), su0 = warp_sum(au0);
            const float sg1 = warp_sum(ag1), su1 = warp_sum(au1);
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(sg0) * su0;
                mid_out[(static_cast<size_t>(tok1) * kQ4TopK + sl1) * kQ4MoeFf + r] = silu_f32(sg1) * su1;
            }
            continue;
        }

        for (int p0 = beg; p0 < end; p0 += 8) {
            const int cnt = (end - p0 < 8) ? (end - p0) : 8;
            const float4* x_ptrs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x_ptrs[j] = (j < cnt)
                    ? reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4D)
                    : nullptr;
            }
            float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = lane; i < (kQ4D >> 4); i += 32) {
                const int cb = i >> 3;
                const float sg = sc_g[cb];
                const float su = sc_u[cb];
                const uint4 g = q4_ld_stream_u4(wg4 + i);
                const uint4 u = q4_ld_stream_u4(wu4 + i);
                float gf0, gf1, gf2, gf3, gf4, gf5, gf6, gf7;
                float gf8, gf9, gfa, gfb, gfc, gfd, gfe, gff;
                float uf0, uf1, uf2, uf3, uf4, uf5, uf6, uf7;
                float uf8, uf9, ufa, ufb, ufc, ufd, ufe, uff;
                fp8x4_e4m3_to_f32x4(g.x, gf0, gf1, gf2, gf3); fp8x4_e4m3_to_f32x4(u.x, uf0, uf1, uf2, uf3);
                fp8x4_e4m3_to_f32x4(g.y, gf4, gf5, gf6, gf7); fp8x4_e4m3_to_f32x4(u.y, uf4, uf5, uf6, uf7);
                fp8x4_e4m3_to_f32x4(g.z, gf8, gf9, gfa, gfb); fp8x4_e4m3_to_f32x4(u.z, uf8, uf9, ufa, ufb);
                fp8x4_e4m3_to_f32x4(g.w, gfc, gfd, gfe, gff); fp8x4_e4m3_to_f32x4(u.w, ufc, ufd, ufe, uff);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        const float4* x4 = x_ptrs[j];
                        const float4 x0 = x4[i * 4 + 0], x1 = x4[i * 4 + 1], x2 = x4[i * 4 + 2], x3 = x4[i * 4 + 3];
                        float pg = 0.0f, pu = 0.0f;
                        pg = fmaf(gf0, x0.x, pg); pu = fmaf(uf0, x0.x, pu);
                        pg = fmaf(gf1, x0.y, pg); pu = fmaf(uf1, x0.y, pu);
                        pg = fmaf(gf2, x0.z, pg); pu = fmaf(uf2, x0.z, pu);
                        pg = fmaf(gf3, x0.w, pg); pu = fmaf(uf3, x0.w, pu);
                        pg = fmaf(gf4, x1.x, pg); pu = fmaf(uf4, x1.x, pu);
                        pg = fmaf(gf5, x1.y, pg); pu = fmaf(uf5, x1.y, pu);
                        pg = fmaf(gf6, x1.z, pg); pu = fmaf(uf6, x1.z, pu);
                        pg = fmaf(gf7, x1.w, pg); pu = fmaf(uf7, x1.w, pu);
                        pg = fmaf(gf8, x2.x, pg); pu = fmaf(uf8, x2.x, pu);
                        pg = fmaf(gf9, x2.y, pg); pu = fmaf(uf9, x2.y, pu);
                        pg = fmaf(gfa, x2.z, pg); pu = fmaf(ufa, x2.z, pu);
                        pg = fmaf(gfb, x2.w, pg); pu = fmaf(ufb, x2.w, pu);
                        pg = fmaf(gfc, x3.x, pg); pu = fmaf(ufc, x3.x, pu);
                        pg = fmaf(gfd, x3.y, pg); pu = fmaf(ufd, x3.y, pu);
                        pg = fmaf(gfe, x3.z, pg); pu = fmaf(ufe, x3.z, pu);
                        pg = fmaf(gff, x3.w, pg); pu = fmaf(uff, x3.w, pu);
                        ag[j] = fmaf(pg, sg, ag[j]);
                        au[j] = fmaf(pu, su, au[j]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < cnt) {
                    const float sg_tot = warp_sum(ag[j]);
                    const float su_tot = warp_sum(au[j]);
                    if (lane == 0) {
                        const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4TopK + exp_slot_idx[p0 + j];
                        mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(sg_tot) * su_tot;
                    }
                }
            }
        }
    }
}

// V6b. Active-Expert-Grouped `0-ULP` Verify MoE Down — Official FP8 (`0-ULP == q4_moe_fp8_down_reduce`).
// Grid: `(256, tile_slots)`, Block: `256` (`8` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_fp8_down_grouped(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const uint4 wv = q4_ld_stream_u4(reinterpret_cast<const uint4*>(
            down_fp8 + (static_cast<size_t>(exp) * kQ4D + r) * kQ4MoeFf) + lane);
        const float s = down_sc[(static_cast<size_t>(exp) * 16u + (r >> 7)) * 4u + (lane >> 3)];
        float w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, wa, wb, wc, wd, we, wf;
        fp8x4_e4m3_to_f32x4(wv.x, w0, w1, w2, w3);
        fp8x4_e4m3_to_f32x4(wv.y, w4, w5, w6, w7);
        fp8x4_e4m3_to_f32x4(wv.z, w8, w9, wa, wb);
        fp8x4_e4m3_to_f32x4(wv.w, wc, wd, we, wf);

        for (int p = beg; p < end; ++p) {
            const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p]) * kQ4TopK + exp_slot_idx[p];
            const float4* x4 = reinterpret_cast<const float4*>(mid_in + pair_idx * kQ4MoeFf);
            const float4 x0 = x4[lane * 4 + 0], x1 = x4[lane * 4 + 1], x2 = x4[lane * 4 + 2], x3 = x4[lane * 4 + 3];
            float prod = 0.0f;
            prod = fmaf(w0, x0.x, prod); prod = fmaf(w1, x0.y, prod); prod = fmaf(w2, x0.z, prod); prod = fmaf(w3, x0.w, prod);
            prod = fmaf(w4, x1.x, prod); prod = fmaf(w5, x1.y, prod); prod = fmaf(w6, x1.z, prod); prod = fmaf(w7, x1.w, prod);
            prod = fmaf(w8, x2.x, prod); prod = fmaf(w9, x2.y, prod); prod = fmaf(wa, x2.z, prod); prod = fmaf(wb, x2.w, prod);
            prod = fmaf(wc, x3.x, prod); prod = fmaf(wd, x3.y, prod); prod = fmaf(we, x3.z, prod); prod = fmaf(wf, x3.w, prod);
            const float acc = warp_sum(prod * s);
            if (lane == 0) branch_part[pair_idx * kQ4D + r] = acc;
        }
    }
}

// V7a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_up_swiglu`).
// Grid: `(64, tile_slots)`, Block: `256` (`1 KiB` SMEM -> `2 CTAs/SM`).
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,
    const uint8_t* __restrict__ gate_up_sc,
    const float* __restrict__ gate_up_sc2,
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const size_t w_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
        const size_t s_base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
        const uint2* wg2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(r) * (kQ4D / 2));
        const uint2* wu2 = reinterpret_cast<const uint2*>(gate_up_u8 + w_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 2));
        const uint8_t* sg_row = gate_up_sc + s_base + static_cast<size_t>(r) * (kQ4D / 16);
        const uint8_t* su_row = gate_up_sc + s_base + static_cast<size_t>(kQ4MoeFf + r) * (kQ4D / 16);
        const float g_sc2 = gate_up_sc2[exp * 2 + 0];
        const float u_sc2 = gate_up_sc2[exp * 2 + 1];

        auto dot16_fp4 = [&](const uint2& gv, const uint2& uv, const float4* x4, int blk, float& bg, float& bu) {
            const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
            bg = 0.0f; bu = 0.0f;
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), x0.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu), x0.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), x0.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu), x0.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), x0.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu), x0.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), x0.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu), x0.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), x1.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu), x1.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), x1.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu), x1.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), x1.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu), x1.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), x1.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu), x1.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), x2.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu), x2.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), x2.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu), x2.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), x2.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu), x2.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), x2.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu), x2.w, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), x3.x, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu), x3.x, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), x3.y, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu), x3.y, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), x3.z, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu), x3.z, bu);
            bg = fmaf(nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), x3.w, bg); bu = fmaf(nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu), x3.w, bu);
        };

        if (end - beg == 1) {
            const int tok0 = exp_tok_idx[beg], sl0 = exp_slot_idx[beg];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk), uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                float bg, bu;
                dot16_fp4(gv, uv, x4_0, blk, bg, bu);
                ag0 = fmaf(bg, sg, ag0); au0 = fmaf(bu, su, au0);
            }
            const float vg = warp_sum(ag0) * g_sc2, vu = warp_sum(au0) * u_sc2;
            if (lane == 0) mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg) * vu;
            continue;
        }
        if (end - beg == 2) {
            const int tok0 = exp_tok_idx[beg], tok1 = exp_tok_idx[beg + 1];
            const int sl0  = exp_slot_idx[beg], sl1  = exp_slot_idx[beg + 1];
            const float4* x4_0 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok0) * kQ4D);
            const float4* x4_1 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok1) * kQ4D);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk), uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                float bg, bu;
                dot16_fp4(gv, uv, x4_0, blk, bg, bu);
                ag0 = fmaf(bg, sg, ag0); au0 = fmaf(bu, su, au0);
                dot16_fp4(gv, uv, x4_1, blk, bg, bu);
                ag1 = fmaf(bg, sg, ag1); au1 = fmaf(bu, su, au1);
            }
            const float vg0 = warp_sum(ag0) * g_sc2, vu0 = warp_sum(au0) * u_sc2;
            const float vg1 = warp_sum(ag1) * g_sc2, vu1 = warp_sum(au1) * u_sc2;
            if (lane == 0) {
                mid_out[(static_cast<size_t>(tok0) * kQ4TopK + sl0) * kQ4MoeFf + r] = silu_f32(vg0) * vu0;
                mid_out[(static_cast<size_t>(tok1) * kQ4TopK + sl1) * kQ4MoeFf + r] = silu_f32(vg1) * vu1;
            }
            continue;
        }

        for (int p0 = beg; p0 < end; p0 += 8) {
            const int cnt = (end - p0 < 8) ? (end - p0) : 8;
            const float4* x_ptrs[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x_ptrs[j] = (j < cnt)
                    ? reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4D)
                    : nullptr;
            }
            float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int blk = lane + it * 32;
                const uint2 gv = q4_ld_stream_u2(wg2 + blk);
                const uint2 uv = q4_ld_stream_u2(wu2 + blk);
                const float sg = s_e4m3[q4_ld_u8(sg_row, static_cast<size_t>(blk))];
                const float su = s_e4m3[q4_ld_u8(su_row, static_cast<size_t>(blk))];
                const float gf0 = nvfp4_e2m1_prmt_f32((gv.x >>  0) & 0xFu), uf0 = nvfp4_e2m1_prmt_f32((uv.x >>  0) & 0xFu);
                const float gf1 = nvfp4_e2m1_prmt_f32((gv.x >>  4) & 0xFu), uf1 = nvfp4_e2m1_prmt_f32((uv.x >>  4) & 0xFu);
                const float gf2 = nvfp4_e2m1_prmt_f32((gv.x >>  8) & 0xFu), uf2 = nvfp4_e2m1_prmt_f32((uv.x >>  8) & 0xFu);
                const float gf3 = nvfp4_e2m1_prmt_f32((gv.x >> 12) & 0xFu), uf3 = nvfp4_e2m1_prmt_f32((uv.x >> 12) & 0xFu);
                const float gf4 = nvfp4_e2m1_prmt_f32((gv.x >> 16) & 0xFu), uf4 = nvfp4_e2m1_prmt_f32((uv.x >> 16) & 0xFu);
                const float gf5 = nvfp4_e2m1_prmt_f32((gv.x >> 20) & 0xFu), uf5 = nvfp4_e2m1_prmt_f32((uv.x >> 20) & 0xFu);
                const float gf6 = nvfp4_e2m1_prmt_f32((gv.x >> 24) & 0xFu), uf6 = nvfp4_e2m1_prmt_f32((uv.x >> 24) & 0xFu);
                const float gf7 = nvfp4_e2m1_prmt_f32((gv.x >> 28) & 0xFu), uf7 = nvfp4_e2m1_prmt_f32((uv.x >> 28) & 0xFu);
                const float gf8 = nvfp4_e2m1_prmt_f32((gv.y >>  0) & 0xFu), uf8 = nvfp4_e2m1_prmt_f32((uv.y >>  0) & 0xFu);
                const float gf9 = nvfp4_e2m1_prmt_f32((gv.y >>  4) & 0xFu), uf9 = nvfp4_e2m1_prmt_f32((uv.y >>  4) & 0xFu);
                const float gfa = nvfp4_e2m1_prmt_f32((gv.y >>  8) & 0xFu), ufa = nvfp4_e2m1_prmt_f32((uv.y >>  8) & 0xFu);
                const float gfb = nvfp4_e2m1_prmt_f32((gv.y >> 12) & 0xFu), ufb = nvfp4_e2m1_prmt_f32((uv.y >> 12) & 0xFu);
                const float gfc = nvfp4_e2m1_prmt_f32((gv.y >> 16) & 0xFu), ufc = nvfp4_e2m1_prmt_f32((uv.y >> 16) & 0xFu);
                const float gfd = nvfp4_e2m1_prmt_f32((gv.y >> 20) & 0xFu), ufd = nvfp4_e2m1_prmt_f32((uv.y >> 20) & 0xFu);
                const float gfe = nvfp4_e2m1_prmt_f32((gv.y >> 24) & 0xFu), ufe = nvfp4_e2m1_prmt_f32((uv.y >> 24) & 0xFu);
                const float gff = nvfp4_e2m1_prmt_f32((gv.y >> 28) & 0xFu), uff = nvfp4_e2m1_prmt_f32((uv.y >> 28) & 0xFu);

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        const float4* x4 = x_ptrs[j];
                        const float4 x0 = x4[blk * 4 + 0], x1 = x4[blk * 4 + 1], x2 = x4[blk * 4 + 2], x3 = x4[blk * 4 + 3];
                        float bg = 0.0f, bu = 0.0f;
                        bg = fmaf(gf0, x0.x, bg); bu = fmaf(uf0, x0.x, bu);
                        bg = fmaf(gf1, x0.y, bg); bu = fmaf(uf1, x0.y, bu);
                        bg = fmaf(gf2, x0.z, bg); bu = fmaf(uf2, x0.z, bu);
                        bg = fmaf(gf3, x0.w, bg); bu = fmaf(uf3, x0.w, bu);
                        bg = fmaf(gf4, x1.x, bg); bu = fmaf(uf4, x1.x, bu);
                        bg = fmaf(gf5, x1.y, bg); bu = fmaf(uf5, x1.y, bu);
                        bg = fmaf(gf6, x1.z, bg); bu = fmaf(uf6, x1.z, bu);
                        bg = fmaf(gf7, x1.w, bg); bu = fmaf(uf7, x1.w, bu);
                        bg = fmaf(gf8, x2.x, bg); bu = fmaf(uf8, x2.x, bu);
                        bg = fmaf(gf9, x2.y, bg); bu = fmaf(uf9, x2.y, bu);
                        bg = fmaf(gfa, x2.z, bg); bu = fmaf(ufa, x2.z, bu);
                        bg = fmaf(gfb, x2.w, bg); bu = fmaf(ufb, x2.w, bu);
                        bg = fmaf(gfc, x3.x, bg); bu = fmaf(ufc, x3.x, bu);
                        bg = fmaf(gfd, x3.y, bg); bu = fmaf(ufd, x3.y, bu);
                        bg = fmaf(gfe, x3.z, bg); bu = fmaf(ufe, x3.z, bu);
                        bg = fmaf(gff, x3.w, bg); bu = fmaf(uff, x3.w, bu);
                        ag[j] = fmaf(bg, sg, ag[j]);
                        au[j] = fmaf(bu, su, au[j]);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < cnt) {
                    const float vg = warp_sum(ag[j]) * g_sc2;
                    const float vu = warp_sum(au[j]) * u_sc2;
                    if (lane == 0) {
                        const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p0 + j]) * kQ4TopK + exp_slot_idx[p0 + j];
                        mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(vg) * vu;
                    }
                }
            }
        }
    }
}

// V7b. Active-Expert-Grouped `0-ULP` Verify MoE Down — ModelOpt NVFP4 (`0-ULP == q4_moe_nvfp4_down_reduce`).
// Grid: `(256, tile_slots)`, Block: `256` (`8` rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048] (raw `dot`, scaled by `top8_w * down_sc2` in reduce8!)
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    __shared__ float s_e4m3[256];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);

        const uint2 dv = q4_ld_stream_u2(reinterpret_cast<const uint2*>(
            down_u8 + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 2)) + lane);
        const float sd = s_e4m3[q4_ld_u8(
            down_sc + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 16),
            static_cast<size_t>(lane))];
        const float w0 = nvfp4_e2m1_prmt_f32((dv.x >>  0) & 0xFu), w1 = nvfp4_e2m1_prmt_f32((dv.x >>  4) & 0xFu);
        const float w2 = nvfp4_e2m1_prmt_f32((dv.x >>  8) & 0xFu), w3 = nvfp4_e2m1_prmt_f32((dv.x >> 12) & 0xFu);
        const float w4 = nvfp4_e2m1_prmt_f32((dv.x >> 16) & 0xFu), w5 = nvfp4_e2m1_prmt_f32((dv.x >> 20) & 0xFu);
        const float w6 = nvfp4_e2m1_prmt_f32((dv.x >> 24) & 0xFu), w7 = nvfp4_e2m1_prmt_f32((dv.x >> 28) & 0xFu);
        const float w8 = nvfp4_e2m1_prmt_f32((dv.y >>  0) & 0xFu), w9 = nvfp4_e2m1_prmt_f32((dv.y >>  4) & 0xFu);
        const float wa = nvfp4_e2m1_prmt_f32((dv.y >>  8) & 0xFu), wb = nvfp4_e2m1_prmt_f32((dv.y >> 12) & 0xFu);
        const float wc = nvfp4_e2m1_prmt_f32((dv.y >> 16) & 0xFu), wd = nvfp4_e2m1_prmt_f32((dv.y >> 20) & 0xFu);
        const float we = nvfp4_e2m1_prmt_f32((dv.y >> 24) & 0xFu), wf = nvfp4_e2m1_prmt_f32((dv.y >> 28) & 0xFu);

        for (int p = beg; p < end; ++p) {
            const size_t pair_idx = static_cast<size_t>(exp_tok_idx[p]) * kQ4TopK + exp_slot_idx[p];
            const float4* m4 = reinterpret_cast<const float4*>(mid_in + pair_idx * kQ4MoeFf);
            const float4 m0 = m4[lane * 4 + 0], m1 = m4[lane * 4 + 1], m2 = m4[lane * 4 + 2], m3 = m4[lane * 4 + 3];
            float bd = 0.0f;
            bd = fmaf(w0, m0.x, bd); bd = fmaf(w1, m0.y, bd); bd = fmaf(w2, m0.z, bd); bd = fmaf(w3, m0.w, bd);
            bd = fmaf(w4, m1.x, bd); bd = fmaf(w5, m1.y, bd); bd = fmaf(w6, m1.z, bd); bd = fmaf(w7, m1.w, bd);
            bd = fmaf(w8, m2.x, bd); bd = fmaf(w9, m2.y, bd); bd = fmaf(wa, m2.z, bd); bd = fmaf(wb, m2.w, bd);
            bd = fmaf(wc, m3.x, bd); bd = fmaf(wd, m3.y, bd); bd = fmaf(we, m3.z, bd); bd = fmaf(wf, m3.w, bd);
            const float dot = warp_sum(bd * sd);
            if (lane == 0) branch_part[pair_idx * kQ4D + r] = dot;
        }
    }
}

// V8a. Active-Expert-Grouped `0-ULP` Verify MoE Up+SwiGLU — FLIST v2 (`0-ULP == q4_moe_flist_up_swiglu`).
// Register-direct 16-row x 16-group (`256` threads = 100% active even at `cnt == 1`!) + bank-conflict-free
// `s_lut4[64][32]` (`8 KiB` SMEM -> `4 CTAs/SM`, `64 KiB` L1 intact, zero inner barriers, zero bank conflicts!).
// Grid: `(32, tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_flist_up_grouped(
    const uint32_t* __restrict__ w13_codes,
    const uint8_t* __restrict__ w13_u8_scales,
    const float* __restrict__ w13_row_scales,
    const uint64_t* __restrict__ w13_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ x_q_i32,     // [B, 512]
    const float* __restrict__ x_scales,      // [B, 16]
    const uint8_t* __restrict__ lut256,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_in_cta = tid >> 4;         // 0..15
    const int g = tid & 15;                  // 0..15
    const int r = static_cast<int>(blockIdx.x) * 16 + row_in_cta;
    if (ti_beg >= ti_end || r >= kQ4MoeFf) return;

    __shared__ uint32_t s_lut4[64][32];
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    __syncthreads();

    const int rg = r;
    const int ru = kQ4MoeFf + r;
    auto finish_pair = [&](int32_t dg, int32_t du, float qg, float qu, float rsc_g, float rsc_u, int tok, int slot) {
        const float xsc = x_scales[static_cast<size_t>(tok) * 16 + g];
        float ag = static_cast<float>(dg) * qg * xsc;
        float au = static_cast<float>(du) * qu * xsc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ag += __shfl_xor_sync(0xffffffffu, ag, off);
            au += __shfl_xor_sync(0xffffffffu, au, off);
        }
        if (g == 0) {
            const size_t pair_idx = static_cast<size_t>(tok) * kQ4TopK + slot;
            mid_out[pair_idx * kQ4MoeFf + r] = silu_f32(ag * rsc_g) * (au * rsc_u);
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        const int total = end - beg;
        if (total <= 0) continue;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * gw;
        const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * gw;
        const float qg = static_cast<float>(
            q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
        const float qu = static_cast<float>(
            q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
        const float rsc_g = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg];
        const float rsc_u = w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru];

        for (int p0 = beg; p0 < end; p0 += 2) {
            const int cnt = (end - p0 < 2) ? (end - p0) : 2;
            const int tok0 = exp_tok_idx[p0];
            const int tok1 = (cnt > 1) ? exp_tok_idx[p0 + 1] : tok0;
            const uint4* xq0 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok0) * 512 + g * 32);
            const uint4* xq1 = reinterpret_cast<const uint4*>(x_q_i32 + static_cast<size_t>(tok1) * 512 + g * 32);
            int32_t dg0, dg1, du0, du1, t2, t3;
            q4_flist_dp4a_group128_t<2>(cg, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, dg0, dg1, t2, t3);
            q4_flist_dp4a_group128_t<2>(cu, xq0, xq1, xq0, xq0, s_lut4, lane, half_bpw, du0, du1, t2, t3);
            finish_pair(dg0, du0, qg, qu, rsc_g, rsc_u, tok0, exp_slot_idx[p0]);
            if (cnt > 1) finish_pair(dg1, du1, qg, qu, rsc_g, rsc_u, tok1, exp_slot_idx[p0 + 1]);
        }
    }
}

// V8b. Active-Expert-Grouped `0-ULP` Verify MoE Down — FLIST v2 (`0-ULP == q4_moe_flist_down_reduce`).
// Register-direct 64-row x 4-group (`256` threads = 100% active even at `cnt == 1`!) + bank-conflict-free
// `s_lut4[64][32]` (`8 KiB` SMEM -> `4 CTAs/SM`, `64 KiB` L1 intact, zero inner barriers, zero bank conflicts!).
// Grid: `(32, tile_slots)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 2) q4_vf_moe_flist_down_grouped(
    const uint32_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_u8_scales,
    const float* __restrict__ w2_row_scales,
    const uint64_t* __restrict__ w2_offsets,
    const uint8_t* __restrict__ half_bpws,
    const int32_t* __restrict__ mid_q_i32,   // [B * 8, 128]
    const float* __restrict__ mid_scales,    // [B * 8, 4]
    const uint8_t* __restrict__ lut256,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ exp_tok_idx,
    const int* __restrict__ exp_slot_idx,
    float* __restrict__ branch_part) {       // [B, 8, 2048]
    const int total_tiles = exp_offsets[257];
    const int chunk = (total_tiles + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
    const int ti_beg = static_cast<int>(blockIdx.y) * chunk;
    const int ti_end = (ti_beg + chunk < total_tiles) ? (ti_beg + chunk) : total_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_in_cta = tid >> 2;         // 0..63
    const int g = tid & 3;                   // 0..3
    const int r = static_cast<int>(blockIdx.x) * 64 + row_in_cta;
    if (ti_beg >= ti_end || r >= kQ4D) return;

    __shared__ uint32_t s_lut4[64][32];
    #pragma unroll
    for (int kl = (tid >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    __syncthreads();

    auto finish_down = [&](int32_t dot, float q8, float rsc, size_t pair_idx) {
        const float msc = mid_scales[pair_idx * 4 + g];
        float a = static_cast<float>(dot) * q8 * msc;
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (g == 0) {
            branch_part[pair_idx * kQ4D + r] = a * rsc;
        }
    };

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const uint32_t pk = static_cast<uint32_t>(exp_offsets[258 + ti]);
        const int exp = static_cast<int>(pk >> 16);
        const int mt = static_cast<int>(pk & 0xFFFFu);
        const int beg = exp_offsets[exp] + mt * 64;
        const int end_all = exp_offsets[exp + 1];
        const int end = (end_all - beg < 64) ? end_all : (beg + 64);
        const int total = end - beg;
        if (total <= 0) continue;

        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(r) * 4u + g) * gw;
        const float q8 = static_cast<float>(
            q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + r) * 4u + g));
        const float rsc = w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];

        for (int p0 = beg; p0 < end; p0 += 2) {
            const int cnt = (end - p0 < 2) ? (end - p0) : 2;
            const size_t p0_idx = static_cast<size_t>(exp_tok_idx[p0]) * kQ4TopK + exp_slot_idx[p0];
            const size_t p1_idx = (cnt > 1) ? (static_cast<size_t>(exp_tok_idx[p0 + 1]) * kQ4TopK + exp_slot_idx[p0 + 1]) : p0_idx;
            const uint4* mq0 = reinterpret_cast<const uint4*>(mid_q_i32 + p0_idx * 128 + g * 32);
            const uint4* mq1 = reinterpret_cast<const uint4*>(mid_q_i32 + p1_idx * 128 + g * 32);
            int32_t d0, d1, t2, t3;
            q4_flist_dp4a_group128_t<2>(cw, mq0, mq1, mq0, mq0, s_lut4, lane, half_bpw, d0, d1, t2, t3);
            finish_down(d0, q8, rsc, p0_idx);
            if (cnt > 1) finish_down(d1, q8, rsc, p1_idx);
        }
    }
}

// V9. Deterministic `k = 0..7` FMA MoE Branch Reducer (`0-ULP == q4_moe_{fp8,nvfp4,flist}_down_reduce`).
// Grid: `(8, B)`, Block: `256` (`8 * 256 = 2048` cols).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_moe_reduce8_shared(
    const float* __restrict__ branch_part,   // [B, 8, 2048]
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ top8_ids,        // [B, 8] (used when `down_sc2 != nullptr`)
    const float* __restrict__ down_sc2,      // [256] or nullptr
    const float* __restrict__ sh_out,        // [B, 2048]
    const float* __restrict__ sh_gate,       // [B]
    float* __restrict__ branch_out) {        // [B, 2048]
    const int t = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (r >= kQ4D) return;

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        float w_k = top8_w[t * kQ4TopK + k];
        if (down_sc2 != nullptr) {
            w_k *= down_sc2[top8_ids[t * kQ4TopK + k]];
        }
        const float ak = branch_part[(static_cast<size_t>(t) * kQ4TopK + k) * kQ4D + r];
        total = fmaf(w_k, ak, total);
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
}

// Packed `uint32_t` vocabulary allow-bitset masking (`Issue #498` / `GrammarBitset.lean`).
// Grid: `(970, rows)` (`970 * 256 = 248,320 == kQ4Vocab`), Block: `256`, `STACK: 0`.
// Sets disallowed tokens (`bit == 0`) to `-INFINITY` while preserving allowed tokens `0-ULP`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_mask_logits_allow_bitset(
    float* __restrict__ logits,              // [rows, 248320]
    const uint32_t* __restrict__ allow_words // [7760]
) {
    const int v = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (v >= kQ4Vocab) return;
    const uint32_t w = allow_words[v >> 5];
    if (((w >> (v & 31)) & 1u) == 0u) {
        logits[static_cast<size_t>(blockIdx.y) * kQ4Vocab + v] = __uint_as_float(0xFF800000u);
    }
}

