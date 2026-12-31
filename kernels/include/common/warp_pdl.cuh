#pragma once
// LeanSonic Shared Blackwell (`sm_120a` / `sm_121a`) CUDA Primitives — Warp, PDL, PTX Math & Quant
// =================================================================================================
// Single Source of Truth for cross-model warp reductions, Programmatic Dependent Launch (PDL),
// `cp.async` safe helpers (zero odd-UR `LDGSTS`), inline PTX transcendentals (zero `CALL.REL.NOINC`),
// IEEE-754 round-up arithmetic (CertifiedHead Cauchy-Schwarz bounds), and BF16/FP8/NVFP4 converters.
// Issue `#1527` Phase 1.

#ifndef __CUDACC_RTC__
#include <stdint.h>
#endif
#include "leansonic_verified.cuh"

namespace leansonic::common {

static_assert(
    leansonic::verified::kSm120MaxSmemPerSmBytes == 102400u,
    "LeanSonic SSOT Blackwell SMEM ceiling mismatch");
static_assert(
    leansonic::verified::kCudaMaxGridYZ == 65535u,
    "LeanSonic SSOT CUDA grid.y/z ceiling mismatch");

// ----------------------------------------------------------------------------
// 1. Warp-Level Reductions & 64-bit Shuffle
// ----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_max_redux_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
#endif
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// ----------------------------------------------------------------------------
// 2. Programmatic Dependent Launch (PDL) & Safe `cp.async` Helpers
// ----------------------------------------------------------------------------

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

template <typename T>
__device__ __forceinline__ const T* pdl_in(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

template <typename T>
__device__ __forceinline__ T* pdl_in_mut(T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)smem_addr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)smem_addr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 3. Inline PTX Transcendentals & Activations (Zero `CALL.REL.NOINC`)
// ----------------------------------------------------------------------------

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

__device__ __forceinline__ float ptx_rsqrt_nr(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y * (1.5f - 0.5f * x * y * y);
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_nr(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y * (2.0f - x * y);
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

// ----------------------------------------------------------------------------
// 4. Directed Round-Up FP32 Arithmetic (CertifiedHead Cauchy-Schwarz Bounds)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float add_ru(float a, float b) {
    float d;
    asm("add.rp.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float mul_ru(float a, float b) {
    float d;
    asm("mul.rp.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float fma_ru(float a, float b, float c) {
    float d;
    asm("fma.rp.f32 %0, %1, %2, %3;\n" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ float sqrt_ru(float a) {
    float d;
    asm("sqrt.rp.f32 %0, %1;\n" : "=f"(d) : "f"(a));
    return d;
}

__device__ __forceinline__ float warp_sum_ru(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = add_ru(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

// ----------------------------------------------------------------------------
// 5. BF16 / UE4M3 / NVFP4 (`E2M1`) Scalar & Pack Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float y;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(y) : "h"(h));
    return y;
}

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* ptr) {
    uint32_t val;
    asm("ld.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ float load_bf16_from_u32(const uint32_t* p, int idx) {
    const uint32_t w = ld_global_u32(p + (idx >> 1));
    const uint16_t h = ((idx & 1) == 0)
        ? static_cast<uint16_t>(w & 0xFFFFu)
        : static_cast<uint16_t>(w >> 16);
    return bf16_to_f32(h);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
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
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1u;
        }
    }
    const uint32_t out = (e4 << 3) | m3;
    return static_cast<uint8_t>(out > 0x7Eu ? 0x7Eu : out);
#endif
}

__device__ __forceinline__ float nvfp4_e2m1_prmt_f32(uint32_t code) {
    const uint32_t sign = (code & 8u) << 28;
    const uint32_t mag = code & 7u;
    uint32_t bits = leansonic::verified::kNvfp4E2m1MagBits0_1615;
    if (mag == 1u) bits = leansonic::verified::kNvfp4E2m1MagBits1_1615;
    else if (mag == 2u) bits = leansonic::verified::kNvfp4E2m1MagBits2_1615;
    else if (mag == 3u) bits = leansonic::verified::kNvfp4E2m1MagBits3_1615;
    else if (mag == 4u) bits = leansonic::verified::kNvfp4E2m1MagBits4_1615;
    else if (mag == 5u) bits = leansonic::verified::kNvfp4E2m1MagBits5_1615;
    else if (mag == 6u) bits = leansonic::verified::kNvfp4E2m1MagBits6_1615;
    else if (mag == 7u) bits = leansonic::verified::kNvfp4E2m1MagBits7_1615;
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_sw(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint32_t mag = 0u;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ float unpack_e2m1_elem(uint2 pk, int idx) {
    const int j = idx & 3;
    const uint32_t word = (idx & 4) ? pk.y : pk.x;
    const uint32_t byte_v = (word >> (8 * j)) & 0xFFu;
    const uint32_t code = (idx & 8) ? (byte_v >> 4) : (byte_v & 0xFu);
    return nvfp4_e2m1_prmt_f32(code);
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

__device__ __forceinline__ int dp4a_u128(uint4 w, uint4 x) {
    int d = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), 0);
    d = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), d);
    d = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), d);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), d);
}

} // namespace leansonic::common
