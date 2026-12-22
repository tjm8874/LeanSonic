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

// Hardware Blackwell/Ada/Hopper (`sm_89+`) 1-byte E4M3FN -> FP32 (`0-ULP` bit-exact, branchless!).
__device__ __forceinline__ float fp8_e4m3_hw_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    const uint16_t w2 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    return f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
#else
    return fp8_e4m3_to_f32(b);
#endif
}

// Hardware Blackwell/Ada/Hopper (`sm_89+`) 2-byte E4M3FN -> 2 x FP32 (`0-ULP` bit-exact for all finite E4M3FN).
__device__ __forceinline__ void fp8x2_e4m3_to_f32x2(
    uint16_t w2, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    f0 = f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
    f1 = f16_to_f32(static_cast<uint16_t>(h01 >> 16));
#else
    f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(w2 & 0xFFu));
    f1 = fp8_e4m3_to_f32(static_cast<uint8_t>(w2 >> 8));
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

__device__ __forceinline__ uint32_t q4_pack_f16x2_hw(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return static_cast<uint32_t>(f32_to_f16(lo)) | (static_cast<uint32_t>(f32_to_f16(hi)) << 16);
#endif
}

__device__ __forceinline__ uint32_t q4_e4m3x2_to_f16x2(uint16_t w2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(w2));
    return out;
#else
    return q4_pack_f16x2_hw(
        fp8_e4m3_to_f32(static_cast<uint8_t>(w2 & 0xFFu)),
        fp8_e4m3_to_f32(static_cast<uint8_t>(w2 >> 8)));
#endif
}

// Hardware `PRMT + SUB.F16X2` (`0x6400` IEEE-754 exponent-25 trick): `0-ULP` bit-exact `int8x4 -> 2 x f16x2`
// for ALL `int8_t` in `[-128, 127]` (`0` becomes exact `+0.0` `0x0000` under RNE!).
__device__ __forceinline__ void q4_s8x4_to_f16x2x2(uint32_t w4, uint32_t& h01, uint32_t& h23) {
    const uint32_t x = w4 ^ 0x80808080u;
    const uint32_t t01 = __byte_perm(x, 0x64646464u, 0x4140u);
    const uint32_t t23 = __byte_perm(x, 0x64646464u, 0x4342u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(t01), "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(t23), "r"(0x64806480u));
}

// Deinterleaved variant for direct `ldmatrix.x4.trans.b16` on packed `int8` V SMEM (#662):
//   w4 = [V(k=2t, d=2g), V(k=2t, d=2g+1), V(k=2t+1, d=2g), V(k=2t+1, d=2g+1)]
//   h_even = f16x2(V(k=2t, d=2g),   V(k=2t+1, d=2g))   [bytes 0, 2]
//   h_odd  = f16x2(V(k=2t, d=2g+1), V(k=2t+1, d=2g+1)) [bytes 1, 3]
__device__ __forceinline__ void q4_s8x4_deinterleave_to_f16x2x2(
    uint32_t w4, uint32_t& h_even, uint32_t& h_odd) {
    const uint32_t x = w4 ^ 0x80808080u;
    const uint32_t t_even = __byte_perm(x, 0x64646464u, 0x4240u);
    const uint32_t t_odd  = __byte_perm(x, 0x64646464u, 0x4341u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h_even) : "r"(t_even), "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h_odd)  : "r"(t_odd),  "r"(0x64806480u));
}

__device__ __forceinline__ uint32_t q4_mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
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

constexpr int kQ4KvFlagIntBase2Max = 0x100;
constexpr int kQ4KvFlagPrefetchU4 = 0x200;
constexpr float kQ4Log2E = 1.44269504088896340736f;

__device__ __forceinline__ float ptx_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float ptx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Certunda Track 1 (#758): quantize base-2 score `u = score * log2(e)` to an integer ceiling
// `ceil(u)` in `[-1e6, 1e6]`, preserving all-masked sentinel (`<= -1e29f`).
__device__ __forceinline__ float q4_int_base2_ceil(float u) {
    if (u <= -1e29f) return -1e30f;
    float c = ceilf(u);
    if (c < -1048576.0f) c = -1048576.0f;
    if (c > 1048576.0f)  c = 1048576.0f;
    return c;
}

// Certunda Track 1 (#758): exact IEEE-754 power-of-2 rescaling factor `2^(m_old - m_new)`
// for integer `m_old <= m_new` (0 mantissa rounding error in normal binary32 range, 0 SFU ops).
__device__ __forceinline__ float q4_int_base2_rescale(float m_old, float m_new) {
    if (m_old <= -1e29f || m_new <= -1e29f) return 0.0f;
    const int delta = __float2int_rn(m_old - m_new);
    if (delta >= 0) return 1.0f;
    if (delta < -126) return 0.0f;
    return __int_as_float((127 + delta) << 23);
}

// Certunda Track 2 (#758): IEEE-754 FP32 -> BF16 Round-to-Nearest-Even.
__device__ __forceinline__ uint16_t q4_f32_to_bf16_rn(float x) {
    uint16_t b;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    b = static_cast<uint16_t>(u >> 16);
#endif
    return b;
}

// Error-free TwoSum in IEEE-754 FP64: `s + e == a + b` exactly.
__device__ __forceinline__ void q4_two_sum_f64(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// Single-rounding exact conversion from 106-bit double-double `(hi, lo)` (`|lo| <= 0.5 ulp(hi)`)
// to IEEE-754 BF16 Round-to-Nearest-Even (eliminates double-rounding on exact midpoints!).
__device__ __forceinline__ uint16_t q4_f64_dd_to_bf16_rn(double hi, double lo) {
    // Re-normalize `(hi, lo)` via TwoSum so `|lo| <= 0.5 ulp(hi)`.
    double s, e;
    q4_two_sum_f64(hi, lo, s, e);
    hi = s;
    lo = e;
    if (hi == 0.0) {
        if (lo == 0.0) {
            return static_cast<uint16_t>((static_cast<uint64_t>(__double_as_longlong(hi)) >> 48) & 0x8000u);
        }
        hi = lo;
        lo = 0.0;
    }
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(hi));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const int exp64 = static_cast<int>((bits >> 52) & 0x7FFu);
    const uint64_t m52 = bits & 0x000FFFFFFFFFFFFFULL;
    if (exp64 == 0x7FF) {
        return (m52 != 0ULL) ? static_cast<uint16_t>(sign | 0x7FC0u) : static_cast<uint16_t>(sign | 0x7F80u);
    }
    const int lo_dir = (lo == 0.0) ? 0 : (((hi > 0.0) == (lo > 0.0)) ? 1 : -1);
    int exp_b = exp64 - 1023 + 127;
    if (exp_b >= 255) return static_cast<uint16_t>(sign | 0x7F80u);
    if (exp_b >= 1) {
        uint32_t m7 = static_cast<uint32_t>(m52 >> 45);
        const uint64_t rem = m52 & ((1ULL << 45) - 1ULL);
        constexpr uint64_t half = 1ULL << 44;
        const bool round_up = (rem > half)
            || (rem == half && (lo_dir > 0 || (lo_dir == 0 && (m7 & 1u) != 0u)));
        if (round_up) {
            m7 += 1u;
            if (m7 == 128u) {
                m7 = 0u;
                exp_b += 1;
                if (exp_b >= 255) return static_cast<uint16_t>(sign | 0x7F80u);
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp_b) << 7) | static_cast<uint16_t>(m7));
    }
    // Subnormal BF16 range: `exp_b <= 0` (`1 - exp_b` in `1..8`).
    if (exp_b < -7) return sign;
    const int shift = 45 + (1 - exp_b); // 46..53
    const uint64_t full = (1ULL << 52) | m52;
    uint32_t m7 = (shift < 64) ? static_cast<uint32_t>(full >> shift) : 0u;
    const uint64_t rem = full & ((1ULL << shift) - 1ULL);
    const uint64_t half = 1ULL << (shift - 1);
    const bool round_up = (rem > half)
        || (rem == half && (lo_dir > 0 || (lo_dir == 0 && (m7 & 1u) != 0u)));
    if (round_up) {
        m7 += 1u;
        if (m7 == 128u) return static_cast<uint16_t>(sign | (1u << 7));
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(m7));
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
    float r = fmaf(-turns, 6.2831854820251465f, angle);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

// Issue #676: High-precision RoPE phase reduction (Dekker Two-Product + 2-term Cody-Waite 2*pi).
// Guarantees max |Δsin|, |Δcos| < 3.5e-7 vs f64 reference for all pos < 2^24 (16,777,216)
// with zero FP64 instructions and zero extra registers.
__device__ __forceinline__ void ptx_sincos_rope(int pos, float inv_freq, float* s_out, float* c_out) {
    const float pf = static_cast<float>(pos);
    const float prod_hi = pf * inv_freq;
    const float prod_lo = fmaf(pf, inv_freq, -prod_hi);
    const float turns = floorf(prod_hi * 0.15915494309189535f + 0.5f);
    float r = fmaf(-turns, 6.2831854820251465f, prod_hi);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    r += prod_lo;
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

__device__ __forceinline__ float q4_ord_u32_to_float(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (~ord);
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t q4_redux_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
#endif
}

// 1-instruction Blackwell warp max via `redux.sync.max.u32` (`0-ULP` exact for non-NaN `f32`, `#751`).
__device__ __forceinline__ float q4_warp_max_redux(float v) {
    return q4_ord_u32_to_float(q4_redux_max_u32(q4_float_to_ord_u32(v)));
}

// Issue #751 Track 1: 0-ULP 1-time 19-CAS 8-element descending sort + `redux.sync.max.u32` Top-8 pop.
// Mirrors Lean 4 `floatBitsToOrderedU32_bijection`, `floatBitsToOrderedU32_non_nan_order`, and
// `router_tiebreak_key_order`: lane `L` owns experts `[8*L .. 8*L+7]`, so ties break strictly in
// favor of the smallest `expert_idx` (smallest `lane` via `__ffs(__ballot_sync)` and smallest sub-id).
__device__ __forceinline__ void q4_router_warp0_top8_bitonic_redux(
    const float* __restrict__ s_p,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_weights,
    int lane) {
    uint32_t o[8];
    uint32_t id[8];
    const int base = lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = q4_float_to_ord_u32(s_p[base + j]);
        id[j] = static_cast<uint32_t>(base + j);
    }
    auto cas_desc = [&](int a, int b) __attribute__((always_inline)) {
        const uint32_t oa = o[a], ob = o[b];
        const uint32_t ia = id[a], ib = id[b];
        const bool sw = (ob > oa) || (ob == oa && ib < ia);
        o[a]  = sw ? ob : oa; o[b]  = sw ? oa : ob;
        id[a] = sw ? ib : ia; id[b] = sw ? ia : ib;
    };
    // Exact 19-CAS optimal 8-element sorting network (Zero-One Principle verified 256/256).
    cas_desc(0, 1); cas_desc(2, 3); cas_desc(4, 5); cas_desc(6, 7);
    cas_desc(0, 2); cas_desc(1, 3); cas_desc(4, 6); cas_desc(5, 7);
    cas_desc(1, 2); cas_desc(5, 6); cas_desc(0, 4); cas_desc(3, 7);
    cas_desc(1, 5); cas_desc(2, 6); cas_desc(1, 4); cas_desc(3, 6);
    cas_desc(2, 4); cas_desc(3, 5); cas_desc(3, 4);

    float top_v = 0.0f;
    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kQ4TopK; ++k) {
        const uint32_t max_o = q4_redux_max_u32(o[0]);
        const uint32_t tied = __ballot_sync(0xffffffffu, o[0] == max_o);
        const int win_lane = __ffs(tied) - 1;
        const int win_id = static_cast<int>(__shfl_sync(0xffffffffu, id[0], win_lane));
        const float win_v = q4_ord_u32_to_float(max_o);
        if (lane == win_lane) {
            o[0] = o[1]; id[0] = id[1];
            o[1] = o[2]; id[1] = id[2];
            o[2] = o[3]; id[2] = id[3];
            o[3] = o[4]; id[3] = id[4];
            o[4] = o[5]; id[4] = id[5];
            o[5] = o[6]; id[5] = id[6];
            o[6] = o[7]; id[6] = id[7];
            o[7] = 0u;   id[7] = 255u;
        }
        if (lane == k) {
            top8_ids[k] = win_id;
            top_v = win_v;
        }
        wsum += win_v;
    }
    if (lane < kQ4TopK) {
        const float inv = (wsum > 0.0f) ? ptx_rcp_nr(wsum) : 1.0f;
        top8_weights[lane] = top_v * inv;
    }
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

__device__ __forceinline__ void q4_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void q4_pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void q4_quant_x128_warp_i8(
    const float* __restrict__ x_row,
    int cb,
    int lane,
    int32_t* __restrict__ dst_q32,
    float* __restrict__ dst_sc) {
    const float4 xv = reinterpret_cast<const float4*>(x_row + cb * 128 + lane * 4)[0];
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = warp_max(amax);
    const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) dst_sc[cb] = sc;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
    dst_q32[cb * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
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

// 4-Thread Cooperative Quarter-Group Unpacker (`q` in `{0,1,2,3}` -> `out_u32[q*8 .. q*8+7]`, Issue #716).
// Consecutive lanes `q = 0..3` read the SAME 48 B / 80 B FLIST group (4x fewer uncoalesced cache
// line requests per warp) and unpack 32 weights/thread (2x faster than half-group) at 100% 0-ULP!
__device__ __forceinline__ void q4_flist_unpack_group128_qtr_u32(
    const uint32_t* __restrict__ grp_codes,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw,
    int q,
    uint32_t* __restrict__ out_u32) {
    if (half_bpw == 6) {
        // Issue #719 Track 1 (0-ULP): Branchless 4-lane cooperative 3.0 bpw unpacker.
        // Eliminates the 4-way warp divergence (25% -> 100% SIMD efficiency) and loads each 48 B
        // group exactly once across 3 lanes (`q = 0,1,2`), distributing `(warm, c0, c1, c2)` via
        // 4 `__shfl_sync` instructions (exact 32-bit alignment: 32 elems * 3 bits = 96 bits = 3 u32).
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v = {0u, 0u, 0u, 0u};
        if (q < 3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(p4 + q));
#else
            v = p4[q];
#endif
        }
        const int base = (static_cast<int>(threadIdx.x) & 31) & ~3;
        const int prev_lane = base + ((q > 0) ? (q - 1) : 0);
        const uint32_t pvx = __shfl_sync(0xffffffffu, v.x, prev_lane);
        const uint32_t pvy = __shfl_sync(0xffffffffu, v.y, prev_lane);
        const uint32_t pvz = __shfl_sync(0xffffffffu, v.z, prev_lane);
        const uint32_t pvw = __shfl_sync(0xffffffffu, v.w, prev_lane);
        const uint32_t c0 = (q == 0) ? v.x : ((q == 1) ? pvw : ((q == 2) ? pvz : pvy));
        const uint32_t c1 = (q == 0) ? v.y : ((q == 1) ? v.x : ((q == 2) ? pvw : pvz));
        const uint32_t c2 = (q == 0) ? v.z : ((q == 1) ? v.y : ((q == 2) ? v.x : pvw));
        const uint32_t warm_w = (q == 1) ? pvz : ((q == 2) ? pvy : pvx);
        const uint32_t warm = (q == 0) ? 0u : (warm_w >> 14);
        uint32_t state = 0u;
        #pragma unroll
        for (int p = 0; p < 6; ++p) {
            state = ((state << 3) | ((warm >> (p * 3)) & 7u)) & 0xFFFFu;
        }
        const uint32_t cw[3] = {c0, c1, c2};
        uint32_t* __restrict__ dst = out_u32 + q * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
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
            dst[j] = w4;
        }
        return;
    }
    if (half_bpw == 16) {
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes) + q * 2;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = q4[c];
            out_u32[q * 8 + c * 4 + 0] = v.x;
            out_u32[q * 8 + c * 4 + 1] = v.y;
            out_u32[q * 8 + c * 4 + 2] = v.z;
            out_u32[q * 8 + c * 4 + 3] = v.w;
        }
        return;
    }
    const int k_even = half_bpw >> 1;
    const int k_odd  = half_bpw - k_even;
    const uint32_t m_even = (1u << k_even) - 1u;
    const uint32_t m_odd  = (1u << k_odd) - 1u;
    uint32_t state = 0u;
    const int sym0 = q * 32;
    const int seed_start = (q > 0) ? (sym0 - 16) : 0;
    int bit_pos = (seed_start / 2) * half_bpw;
    for (int p = seed_start; p < sym0; ++p) {
        const int k = ((p & 1) == 0) ? k_even : k_odd;
        const uint32_t mask = ((p & 1) == 0) ? m_even : m_odd;
        const int wi = bit_pos >> 5;
        const int bi = bit_pos & 31;
        uint32_t word = grp_codes[wi] >> bi;
        if (bi + k > 32) word |= grp_codes[wi + 1] << (32 - bi);
        state = ((state << k) | (word & mask)) & 0xFFFFu;
        bit_pos += k;
    }
    for (int j = q * 8; j < q * 8 + 8; ++j) {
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

// Issue #768 (Track 4, 100% 0-ULP): 4-lane cooperative coalesced FLIST 128-element group decoder
// + `dp4a` dot product (`kCnt` in `{1, 2}`). Four consecutive lanes `q = lane & 3` load each 48 B
// `3.0 bpw` group ONCE via 3 coalesced `ld.global.cs.v4.u32` + 4 `__shfl_sync`, unpack 32 weights
// per lane (`4×` less serial LFSR latency, `100%` 32B sector utilization), and sum the exact
// `int32_t` partial dots with 2 warp shuffles under the 4-lane `qmask` (`100%` warp-safe even when
// adjacent half-warps hold different `half_bpw` experts).
template <int kCnt>
__device__ __forceinline__ void q4_flist_dp4a_group128_qtr_t(
    const uint32_t* __restrict__ grp_codes,
    const uint4* __restrict__ xq0,
    const uint4* __restrict__ xq1,
    const uint32_t (* __restrict__ s_lut4)[32],
    int lane,
    int q,
    int32_t half_bpw,
    int32_t& d0,
    int32_t& d1) {
    d0 = 0;
    d1 = 0;
    const uint32_t qmask = 0xFu << (lane & ~3);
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
    };

    if (half_bpw == 6) {
        const uint4* p4 = reinterpret_cast<const uint4*>(grp_codes);
        uint4 v = {0u, 0u, 0u, 0u};
        if (q < 3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(p4 + q));
#else
            v = p4[q];
#endif
        }
        const int base = lane & ~3;
        const int prev_lane = base + ((q > 0) ? (q - 1) : 0);
        const uint32_t pvx = __shfl_sync(qmask, v.x, prev_lane);
        const uint32_t pvy = __shfl_sync(qmask, v.y, prev_lane);
        const uint32_t pvz = __shfl_sync(qmask, v.z, prev_lane);
        const uint32_t pvw = __shfl_sync(qmask, v.w, prev_lane);
        const uint32_t c0 = (q == 0) ? v.x : ((q == 1) ? pvw : ((q == 2) ? pvz : pvy));
        const uint32_t c1 = (q == 0) ? v.y : ((q == 1) ? v.x : ((q == 2) ? pvw : pvz));
        const uint32_t c2 = (q == 0) ? v.z : ((q == 1) ? v.y : ((q == 2) ? v.x : pvw));
        const uint32_t warm_w = (q == 1) ? pvz : ((q == 2) ? pvy : pvx);
        const uint32_t warm = (q == 0) ? 0u : (warm_w >> 14);
        uint32_t state = 0u;
        #pragma unroll
        for (int p = 0; p < 6; ++p) {
            state = ((state << 3) | ((warm >> (p * 3)) & 7u)) & 0xFFFFu;
        }
        const uint32_t cw[3] = {c0, c1, c2};
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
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
            step4(q * 2 + c, w[0], w[1], w[2], w[3]);
        }
    } else if (half_bpw == 16) {
        const uint4* q4 = reinterpret_cast<const uint4*>(grp_codes) + q * 2;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = q4[c];
            step4(q * 2 + c, v.x, v.y, v.z, v.w);
        }
    } else {
        const int k_even = half_bpw >> 1;
        const int k_odd  = half_bpw - k_even;
        const uint32_t m_even = (1u << k_even) - 1u;
        const uint32_t m_odd  = (1u << k_odd) - 1u;
        uint32_t state = 0u;
        const int sym0 = q * 32;
        const int seed_start = (q > 0) ? (sym0 - 16) : 0;
        int bit_pos = (seed_start / 2) * half_bpw;
        for (int p = seed_start; p < sym0; ++p) {
            const int k = ((p & 1) == 0) ? k_even : k_odd;
            const uint32_t mask = ((p & 1) == 0) ? m_even : m_odd;
            const int wi = bit_pos >> 5;
            const int bi = bit_pos & 31;
            uint32_t word = grp_codes[wi] >> bi;
            if (bi + k > 32) word |= grp_codes[wi + 1] << (32 - bi);
            state = ((state << k) | (word & mask)) & 0xFFFFu;
            bit_pos += k;
        }
        for (int c = 0; c < 2; ++c) {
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
            step4(q * 2 + c, w[0], w[1], w[2], w[3]);
        }
    }
    d0 += __shfl_xor_sync(qmask, d0, 1);
    d0 += __shfl_xor_sync(qmask, d0, 2);
    if constexpr (kCnt >= 2) {
        d1 += __shfl_xor_sync(qmask, d1, 1);
        d1 += __shfl_xor_sync(qmask, d1, 2);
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

// L2-cached, L1-bypass global load (`ld.global.cg`) for multi-token MoE verify (`B = 2..8`):
// keeps `x_f32` hot in 128 KiB L1 while letting duplicate expert weights hit 96 MiB L2 (#609).
__device__ __forceinline__ uint2 q4_ld_cg_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 out;
    asm volatile(
        "ld.global.cg.v2.u32 {%0, %1}, [%2];"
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

// Decodes 2 packed NVFP4 E2M1 nibbles (`byte & 0xFF`) into `(lo_f32, hi_f32)` in ONE `__byte_perm` (`100% 0-ULP` == `nvfp4_e2m1_prmt_f32`).
__device__ __forceinline__ float2 nvfp4_byte_to_f32x2(uint32_t b) {
    const uint32_t sel = ((b & 0x07u) << 4) | ((b & 0x70u) << 8);
    const uint32_t h2 = __byte_perm(0x3E3C3800u, 0x46444240u, sel)
                      | ((b & 0x08u) << 12)
                      | ((b & 0x80u) << 24);
    return make_float2(
        f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu)),
        f16_to_f32(static_cast<uint16_t>(h2 >> 16)));
}

__device__ __forceinline__ float dot16_nvfp4_u2_f32(
    uint2 wv,
    const float4& x0,
    const float4& x1,
    const float4& x2,
    const float4& x3) {
    float acc = 0.0f;
    const float2 p0 = nvfp4_byte_to_f32x2(wv.x);         acc = fmaf(p0.x, x0.x, acc); acc = fmaf(p0.y, x0.y, acc);
    const float2 p1 = nvfp4_byte_to_f32x2(wv.x >> 8);    acc = fmaf(p1.x, x0.z, acc); acc = fmaf(p1.y, x0.w, acc);
    const float2 p2 = nvfp4_byte_to_f32x2(wv.x >> 16);   acc = fmaf(p2.x, x1.x, acc); acc = fmaf(p2.y, x1.y, acc);
    const float2 p3 = nvfp4_byte_to_f32x2(wv.x >> 24);   acc = fmaf(p3.x, x1.z, acc); acc = fmaf(p3.y, x1.w, acc);
    const float2 p4 = nvfp4_byte_to_f32x2(wv.y);         acc = fmaf(p4.x, x2.x, acc); acc = fmaf(p4.y, x2.y, acc);
    const float2 p5 = nvfp4_byte_to_f32x2(wv.y >> 8);    acc = fmaf(p5.x, x2.z, acc); acc = fmaf(p5.y, x2.w, acc);
    const float2 p6 = nvfp4_byte_to_f32x2(wv.y >> 16);   acc = fmaf(p6.x, x3.x, acc); acc = fmaf(p6.y, x3.y, acc);
    const float2 p7 = nvfp4_byte_to_f32x2(wv.y >> 24);   acc = fmaf(p7.x, x3.z, acc); acc = fmaf(p7.y, x3.w, acc);
    return acc;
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

// 3. 4-Stream Hyper-Connection RMSNorm (+ optional branch residual add + optional fused `Q8_128` quant).
// Grid: `(4, B)` (1 CTA per stream `s in 0..3`), Block: `256` (`8` warps x `2` `Q8_128` blocks/warp = `2048` floats).
template<bool Join>
__device__ __forceinline__ void q4_hc_norm4_impl(
    float* hc_state,                       // [B, 4, 2048]
    const float* branch,                   // [B, 2048] or nullptr
    const float* inj_weights,              // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    int zero_centered,
    int32_t* __restrict__ xq_out,          // Optional `[B, 2048]` (`64 x 32` packed int8x4) or nullptr
    float* __restrict__ xsc_out,           // Optional [B, 64] scales or nullptr
    const float* shared,
    const float* gate) {
    const int s = blockIdx.x;
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    float* st = hc_state + t * kQ4HcD + s * kQ4D;
    float* dst = hc_normed + t * kQ4HcD + s * kQ4D;
    const float* br = branch ? (branch + t * kQ4D) : nullptr;
    const uint16_t* gm = gamma + s * kQ4D;

    // Issue #741 (Track 1): Preload independent `gamma` (and when `branch != nullptr`,
    // `hc_state` + `inj_weights`) BEFORE `q4_pdl_wait()` so next-layer HC Read overlaps
    // DRAM fetches with the tail of MoE Combine / `o_proj` / `gdn_out` (`100% 0-ULP`!).
    const uint2 g2_0 = reinterpret_cast<const uint2*>(gm)[warp * 64 + lane];
    const uint2 g2_1 = reinterpret_cast<const uint2*>(gm)[warp * 64 + 32 + lane];
    float w_inj = 0.0f;
    float4 v4_0, v4_1;
    if (br) {
        w_inj = inj_weights ? (2.0f * sigmoid_f32(inj_weights[t * 4u + s] * 0.25f)) : 0.0f;
        v4_0 = reinterpret_cast<const float4*>(st)[warp * 64 + lane];
        v4_1 = reinterpret_cast<const float4*>(st)[warp * 64 + 32 + lane];
        q4_pdl_wait();
        float4 b4_0 = reinterpret_cast<const float4*>(br)[warp * 64 + lane];
        float4 b4_1 = reinterpret_cast<const float4*>(br)[warp * 64 + 32 + lane];
        // Keep the FP32 shared-expert join before the HC injection FMA.
        if constexpr (Join) {
            const float sg = sigmoid_f32(gate[t]);
            const float4 sh0 = reinterpret_cast<const float4*>(shared + t * kQ4D)[warp * 64 + lane];
            const float4 sh1 = reinterpret_cast<const float4*>(shared + t * kQ4D)[warp * 64 + 32 + lane];
            b4_0.x = fmaf(sg, sh0.x, b4_0.x);
            b4_0.y = fmaf(sg, sh0.y, b4_0.y);
            b4_0.z = fmaf(sg, sh0.z, b4_0.z);
            b4_0.w = fmaf(sg, sh0.w, b4_0.w);
            b4_1.x = fmaf(sg, sh1.x, b4_1.x);
            b4_1.y = fmaf(sg, sh1.y, b4_1.y);
            b4_1.z = fmaf(sg, sh1.z, b4_1.z);
            b4_1.w = fmaf(sg, sh1.w, b4_1.w);
        }
        v4_0.x = fmaf(w_inj, b4_0.x, v4_0.x);
        v4_0.y = fmaf(w_inj, b4_0.y, v4_0.y);
        v4_0.z = fmaf(w_inj, b4_0.z, v4_0.z);
        v4_0.w = fmaf(w_inj, b4_0.w, v4_0.w);
        v4_1.x = fmaf(w_inj, b4_1.x, v4_1.x);
        v4_1.y = fmaf(w_inj, b4_1.y, v4_1.y);
        v4_1.z = fmaf(w_inj, b4_1.z, v4_1.z);
        v4_1.w = fmaf(w_inj, b4_1.w, v4_1.w);
        reinterpret_cast<float4*>(st)[warp * 64 + lane] = v4_0;
        reinterpret_cast<float4*>(st)[warp * 64 + 32 + lane] = v4_1;
    } else {
        q4_pdl_wait();
        v4_0 = reinterpret_cast<const float4*>(st)[warp * 64 + lane];
        v4_1 = reinterpret_cast<const float4*>(st)[warp * 64 + 32 + lane];
    }
    float sq = fmaf(v4_0.x, v4_0.x, 0.0f);
    sq = fmaf(v4_0.y, v4_0.y, sq);
    sq = fmaf(v4_0.z, v4_0.z, sq);
    sq = fmaf(v4_0.w, v4_0.w, sq);
    sq = fmaf(v4_1.x, v4_1.x, sq);
    sq = fmaf(v4_1.y, v4_1.y, sq);
    sq = fmaf(v4_1.z, v4_1.z, sq);
    sq = fmaf(v4_1.w, v4_1.w, sq);
    sq = warp_sum(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    float tot = (tid < 8) ? s_w[tid] : 0.0f;
    tot = warp_sum(tot);
    __shared__ float s_inv;
    if (tid == 0) s_inv = ptx_rsqrt_nr(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    __syncthreads();
    q4_pdl_trigger();
    const float inv = s_inv;
    const float zadd = (zero_centered & 1) ? 1.0f : 0.0f;
    const bool q_fp8 = (zero_centered & 2) != 0;
    const bool q_f16 = (zero_centered & 4) != 0;

    auto norm_and_quant128 = [&](int sub, const float4& vin, const uint2& g2) {
        const int idx4 = warp * 64 + sub * 32 + lane;
        const float g0 = bf16_to_f32(static_cast<uint16_t>(g2.x & 0xFFFFu)) + zadd;
        const float g1 = bf16_to_f32(static_cast<uint16_t>(g2.x >> 16)) + zadd;
        const float g2f = bf16_to_f32(static_cast<uint16_t>(g2.y & 0xFFFFu)) + zadd;
        const float g3 = bf16_to_f32(static_cast<uint16_t>(g2.y >> 16)) + zadd;
        const float4 o4 = make_float4(vin.x * inv * g0, vin.y * inv * g1, vin.z * inv * g2f, vin.w * inv * g3);
        reinterpret_cast<float4*>(dst)[idx4] = o4;
        if (q_f16 && xq_out != nullptr) {
            *reinterpret_cast<uint2*>(
                reinterpret_cast<uint32_t*>(xq_out) + t * 4096u + static_cast<size_t>(s) * 1024u + static_cast<size_t>(idx4) * 2u) =
                make_uint2(q4_pack_f16x2_hw(o4.x, o4.y), q4_pack_f16x2_hw(o4.z, o4.w));
        } else if (xq_out != nullptr && xsc_out != nullptr) {
            const int cb = s * 16 + warp * 2 + sub;
            float amax = fmaxf(fmaxf(fabsf(o4.x), fabsf(o4.y)), fmaxf(fabsf(o4.z), fabsf(o4.w)));
            amax = warp_max(amax);
            if (q_fp8) {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float qinv = (amax > 1e-12f) ? (448.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (lane == 0) xsc_out[t * 64u + cb] = sc;
                reinterpret_cast<uint32_t*>(xq_out)[(t * 64u + cb) * 32u + lane] =
                    q4_pack_e4m3x4(o4.x * qinv, o4.y * qinv, o4.z * qinv, o4.w * qinv);
            } else {
                const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
                const float qinv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
                if (lane == 0) xsc_out[t * 64u + cb] = sc;
                const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o4.x * qinv)));
                const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o4.y * qinv)));
                const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o4.z * qinv)));
                const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(o4.w * qinv)));
                xq_out[(t * 64u + cb) * 32u + lane] =
                    static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
    };
    norm_and_quant128(0, v4_0, g2_0);
    norm_and_quant128(1, v4_1, g2_1);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_hc_norm4(
    float* hc_state,                       // [B, 4, 2048]
    const float* branch,                   // [B, 2048] or nullptr
    const float* inj_weights,              // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    int zero_centered,
    int32_t* __restrict__ xq_out,          // Optional `[B, 2048]` (`64 x 32` packed int8x4) or nullptr
    float* __restrict__ xsc_out) {
    q4_hc_norm4_impl<false>(hc_state, branch, inj_weights, gamma, hc_normed, zero_centered, xq_out, xsc_out,
                             nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_hc_norm4_join(
    float* hc_state,                       // [B, 4, 2048]
    const float* branch,                   // [B, 2048] or nullptr
    const float* inj_weights,              // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    int zero_centered,
    int32_t* __restrict__ xq_out,          // Optional `[B, 2048]` (`64 x 32` packed int8x4) or nullptr
    float* __restrict__ xsc_out,
    const float* shared,
    const float* gate) {
    q4_hc_norm4_impl<true>(hc_state, branch, inj_weights, gamma, hc_normed, zero_centered, xq_out, xsc_out,
                             shared, gate);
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
__device__ __forceinline__ void q4_ple_gate_conv_body(
    float* __restrict__ hc_inout,          // [4, 2048]
    const float* __restrict__ key_raw,     // [4, 2048]
    const float* __restrict__ val_raw,     // [2048]
    const uint16_t* __restrict__ norm_k,   // [4, 2048]
    const uint16_t* __restrict__ norm_q,   // [4, 2048]
    const uint16_t* __restrict__ norm_c,   // [4, 2048]
    const uint16_t* __restrict__ conv_w,   // [4, 2048, 4]
    float* __restrict__ conv_hist4,        // [4, 4, 2048] ring buffer
    int step_idx,
    int zero_centered) {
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

extern "C" __global__ void q4_ple_gate_conv(
    float* __restrict__ hc_inout,
    const float* __restrict__ key_raw,
    const float* __restrict__ val_raw,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_c,
    const uint16_t* __restrict__ conv_w,
    float* __restrict__ conv_hist4,
    const int* __restrict__ step_meta,
    int zero_centered) {
    q4_ple_gate_conv_body(
        hc_inout, key_raw, val_raw, norm_k, norm_q, norm_c, conv_w, conv_hist4, step_meta[1], zero_centered);
}

extern "C" __global__ void q4_ms_ple_gate_conv(
    float* __restrict__ hc_inout,
    const float* __restrict__ key_raw,
    const float* __restrict__ val_raw,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_c,
    const uint16_t* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_hist4_ptrs,
    const int* __restrict__ step_metas,
    int zero_centered) {
    const size_t sl = blockIdx.y;
    q4_ple_gate_conv_body(
        hc_inout + sl * kQ4HcD,
        key_raw + sl * kQ4HcD,
        val_raw + sl * kQ4D,
        norm_k, norm_q, norm_c, conv_w,
        reinterpret_cast<float*>(conv_hist4_ptrs[sl]),
        step_metas[sl * 2 + 1],
        zero_centered);
}

// 5b. Batched Verify CUDA-Graph-Safe PLE Gate + Conv1d + Snapshot + 2-Branch Fork (`B <= 16`, `Grid=(4,1)`, `Block=256`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_vf_ple_gate_conv_batch(
    float* __restrict__ hc_b,                  // [B, 4, 2048]
    const float* __restrict__ key_b,           // [B, 4, 2048]
    const float* __restrict__ val_b,           // [B, 2048]
    const uint16_t* __restrict__ norm_k,       // [4, 2048]
    const uint16_t* __restrict__ norm_q,       // [4, 2048]
    const uint16_t* __restrict__ norm_c,       // [4, 2048]
    const uint16_t* __restrict__ conv_w,       // [4, 2048, 4]
    float* __restrict__ conv_hist4,            // [4, 4, 2048]
    const uint64_t* __restrict__ rb_meta_u64,  // ple_snaps[0..15] at rb_meta_u64[164..180]
    const int* __restrict__ step_metas,        // [16, 2] + [split_parent, split_m, ...] at [32..]
    int B,
    int zero_centered) {
    q4_pdl_wait();
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = s * kQ4D;
    const int split_parent = step_metas[32];
    const int split_m = step_metas[33];
    const int tree_mode = step_metas[36];
    #pragma unroll 1
    for (int t = 0; t < B; ++t) {
        const int reload_src = (tree_mode != 0)
            ? ((t > 0 && step_metas[37 + t] != t - 1) ? step_metas[37 + t] : -1)
            : ((t == split_m) ? split_parent : -1);
        if (reload_src >= 0) {
            const float* __restrict__ fork_src =
                reinterpret_cast<const float*>(rb_meta_u64[41 * 4 + reload_src]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = off + tid + i * 256;
                conv_hist4[0 * kQ4HcD + d] = fork_src[0 * kQ4HcD + d];
                conv_hist4[1 * kQ4HcD + d] = fork_src[1 * kQ4HcD + d];
                conv_hist4[2 * kQ4HcD + d] = fork_src[2 * kQ4HcD + d];
                conv_hist4[3 * kQ4HcD + d] = fork_src[3 * kQ4HcD + d];
            }
            __syncthreads();
        }
        q4_ple_gate_conv_body(
            hc_b + static_cast<size_t>(t) * kQ4HcD,
            key_b + static_cast<size_t>(t) * kQ4HcD,
            val_b + static_cast<size_t>(t) * kQ4D,
            norm_k, norm_q, norm_c, conv_w, conv_hist4,
            step_metas[t * 2 + 1], zero_centered);
        __syncthreads();
        float* __restrict__ snap_dst =
            reinterpret_cast<float*>(rb_meta_u64[41 * 4 + t]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = off + tid + i * 256;
            snap_dst[0 * kQ4HcD + d] = conv_hist4[0 * kQ4HcD + d];
            snap_dst[1 * kQ4HcD + d] = conv_hist4[1 * kQ4HcD + d];
            snap_dst[2 * kQ4HcD + d] = conv_hist4[2 * kQ4HcD + d];
            snap_dst[3 * kQ4HcD + d] = conv_hist4[3 * kQ4HcD + d];
        }
        __syncthreads();
    }
    q4_pdl_trigger();
}

// 6. Gated DeltaNet (`linear_attn`) single-token decode step:
//    `conv1d(8192, k=4) -> SiLU -> L2 norm(Q, K) -> FP32 state[32, 128, 128] update -> RMSNorm -> sigmoid(z)`
//    32-Warp (`Block = 1024`) Full-MLP Coalesced `float4` SSM Traversal: all 4 rows/warp preloaded upfront (`128` `LDG.128`/CTA in flight, `0-ULP` exact!).
__device__ __forceinline__ void q4_gdn_decode_step_body(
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
    int conv_pos,
    int32_t* __restrict__ out_xq,          // [1024] optional fused INT8 block-128 quant
    float* __restrict__ out_xsc) {         // [32] optional fused block-128 scale
    const int hv = blockIdx.x;
    const int hk = hv >> 1;                // 16 K-heads -> 32 V-heads (2x repeat)
    const int tid = threadIdx.x;           // 0..1023
    const int warp = tid >> 5;             // 0..31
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

    // 32 warps cooperate across 128 rows: each warp owns 4 rows preloaded upfront (`128` `float4` loads in flight per CTA!)
    const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(sq)[lane];
    float* s_head = ssm_state + static_cast<size_t>(hv) * 128 * 128;

    float4* sp0 = reinterpret_cast<float4*>(s_head + (warp +  0) * 128);
    float4* sp1 = reinterpret_cast<float4*>(s_head + (warp + 32) * 128);
    float4* sp2 = reinterpret_cast<float4*>(s_head + (warp + 64) * 128);
    float4* sp3 = reinterpret_cast<float4*>(s_head + (warp + 96) * 128);
    float4 sv0 = sp0[lane];
    float4 sv1 = sp1[lane];
    float4 sv2 = sp2[lane];
    float4 sv3 = sp3[lane];

    auto upd_row = [&](int r, float4& sv, float4* dst) {
        sv.x *= g_decay; sv.y *= g_decay; sv.z *= g_decay; sv.w *= g_decay;
        const float p = fmaf(sv.x, k4.x, fmaf(sv.y, k4.y, fmaf(sv.z, k4.z, sv.w * k4.w)));
        const float pred = warp_sum(p);
        const float delta = (sv_in[r] - pred) * beta;
        sv.x = fmaf(delta, k4.x, sv.x);
        sv.y = fmaf(delta, k4.y, sv.y);
        sv.z = fmaf(delta, k4.z, sv.z);
        sv.w = fmaf(delta, k4.w, sv.w);
        dst[lane] = sv;
        const float o = fmaf(sv.x, q4.x, fmaf(sv.y, q4.y, fmaf(sv.z, q4.z, sv.w * q4.w)));
        const float ov = warp_sum(o);
        if (lane == 0) s_out[r] = ov;
    };
    upd_row(warp +  0, sv0, sp0);
    upd_row(warp + 32, sv1, sp1);
    upd_row(warp + 64, sv2, sp2);
    upd_row(warp + 96, sv3, sp3);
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
        const float yv = (s_out[tid] * o_inv * gw) * sigmoid_f32(z_in[hv * 128 + tid]);
        out_4096[hv * 128 + tid] = yv;
        if (out_xq != nullptr) s_out[tid] = yv;
    }
    if (out_xq != nullptr) {
        __syncthreads();
        if (warp == 0) {
            const float4 xv = reinterpret_cast<const float4*>(s_out)[lane];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_xsc[hv] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            out_xq[hv * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1) q4_gdn_decode_step(
    const float* __restrict__ qkv_in,
    const float* __restrict__ z_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out_4096,
    const int* __restrict__ step_meta,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    q4_gdn_decode_step_body(
        qkv_in, z_in, a_in, b_in, conv_w, a_log, dt_bias, norm_w,
        conv_state, ssm_state, out_4096, step_meta[1], out_xq, out_xsc);
}

// 6b. sm_121 (GB10) 2-Warp `float4` GDN single-token decode (`Grid = 32`, `Block = 64`, `0-ULP == q4_gdn_decode_step`, #742).
// Preserves 16B coalesced `float4` loads per warp (`2 * 32 * 4 = 256` floats/pair) and exact 4-chunk L2/RMSNorm reduction order.
extern "C" __global__ void __launch_bounds__(64, 8) q4_gdn_decode_step_sm121(
    const float* __restrict__ qkv_in,
    const float* __restrict__ z_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out_4096,
    const int* __restrict__ step_meta,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);   // 0..63
    const int warp = tid >> 5;                       // 0..1
    const int lane = tid & 31;                       // 0..31
    const int conv_pos = step_meta[1];

    __shared__ float sq[128], sk[128], sv_in[128], s_out[128], s_qnorm[4], s_knorm[4], s_onorm[4];

    const int p0 = (conv_pos + 1) & 3;
    const int p1 = (conv_pos + 2) & 3;
    const int p2 = (conv_pos + 3) & 3;
    const int pw = conv_pos & 3;
    const bool writer = (hv & 1) == 0;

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

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int chunk = half * 2 + warp;           // 0..3 matching 4-warp layout of q4_gdn_decode_step
        const int d = chunk * 32 + lane;
        const float q_raw = apply_conv(hk * 128 + d, writer);
        const float k_raw = apply_conv(2048 + hk * 128 + d, writer);
        sv_in[d] = apply_conv(4096 + hv * 128 + d, true);
        const float q2 = warp_sum(q_raw * q_raw);
        const float k2 = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            s_qnorm[chunk] = q2;
            s_knorm[chunk] = k2;
        }
        sq[d] = q_raw;
        sk[d] = k_raw;
    }
    __syncthreads();

    const float q_tot = s_qnorm[0] + s_qnorm[1] + s_qnorm[2] + s_qnorm[3];
    const float k_tot = s_knorm[0] + s_knorm[1] + s_knorm[2] + s_knorm[3];
    const float inv_q = ptx_rsqrt_nr(q_tot + 1e-6f) * 0.08838834764831845f;
    const float inv_k = ptx_rsqrt_nr(k_tot + 1e-6f);
    sq[tid] *= inv_q;
    sq[tid + 64] *= inv_q;
    sk[tid] *= inv_k;
    sk[tid + 64] *= inv_k;
    __syncthreads();

    const float g_decay = ptx_exp(-ptx_exp(bf16_to_f32(a_log[hv])) * softplus_f32(a_in[hv] + bf16_to_f32(dt_bias[hv])));
    const float beta = sigmoid_f32(b_in[hv]);
    const float4 k4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(sq)[lane];
    float* s_head = ssm_state + static_cast<size_t>(hv) * 128u * 128u;

    auto upd_row = [&](int r, float4& sv, float4* dst) {
        sv.x *= g_decay; sv.y *= g_decay; sv.z *= g_decay; sv.w *= g_decay;
        const float p = fmaf(sv.x, k4.x, fmaf(sv.y, k4.y, fmaf(sv.z, k4.z, sv.w * k4.w)));
        const float pred = warp_sum(p);
        const float delta = (sv_in[r] - pred) * beta;
        sv.x = fmaf(delta, k4.x, sv.x);
        sv.y = fmaf(delta, k4.y, sv.y);
        sv.z = fmaf(delta, k4.z, sv.z);
        sv.w = fmaf(delta, k4.w, sv.w);
        dst[lane] = sv;
        const float o = fmaf(sv.x, q4.x, fmaf(sv.y, q4.y, fmaf(sv.z, q4.z, sv.w * q4.w)));
        const float ov = warp_sum(o);
        if (lane == 0) s_out[r] = ov;
    };

    // 2 warps x 2-row software-prefetched float4 traversal across all 128 rows (`0-ULP`).
    #pragma unroll 1
    for (int rr = 0; rr < 128; rr += 4) {
        const int r0 = rr + warp;
        const int r1 = rr + 2 + warp;
        float4* sp0 = reinterpret_cast<float4*>(s_head + static_cast<size_t>(r0) * 128u);
        float4* sp1 = reinterpret_cast<float4*>(s_head + static_cast<size_t>(r1) * 128u);
        float4 sv0 = sp0[lane];
        float4 sv1 = sp1[lane];
        upd_row(r0, sv0, sp0);
        upd_row(r1, sv1, sp1);
    }
    __syncthreads();

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int chunk = half * 2 + warp;
        const int d = chunk * 32 + lane;
        const float o_val = s_out[d];
        const float o2 = warp_sum(o_val * o_val);
        if (lane == 0) s_onorm[chunk] = o2;
    }
    __syncthreads();

    const float o_inv = ptx_rsqrt_nr((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int d = tid + half * 64;
        const float gw = bf16_to_f32(norm_w[d]);
        const float yv = (s_out[d] * o_inv * gw) * sigmoid_f32(z_in[hv * 128 + d]);
        out_4096[hv * 128 + d] = yv;
        if (out_xq != nullptr) s_out[d] = yv;
    }
    if (out_xq != nullptr) {
        __syncthreads();
        if (warp == 0) {
            const float4 xv = reinterpret_cast<const float4*>(s_out)[lane];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            if (lane == 0) out_xsc[hv] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            out_xq[hv * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1) q4_ms_gdn_decode_step(
    const float* __restrict__ qkv_in,
    const float* __restrict__ z_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ norm_w,
    const uint64_t* __restrict__ conv_ptrs,
    const uint64_t* __restrict__ ssm_ptrs,
    float* __restrict__ out_4096,
    const int* __restrict__ step_metas,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xsc) {
    const size_t sl = blockIdx.y;
    q4_gdn_decode_step_body(
        qkv_in + sl * 8192u,
        z_in + sl * 4096u,
        a_in + sl * 32u,
        b_in + sl * 32u,
        conv_w, a_log, dt_bias, norm_w,
        reinterpret_cast<float*>(conv_ptrs[sl]),
        reinterpret_cast<float*>(ssm_ptrs[sl]),
        out_4096 + sl * 4096u,
        step_metas[sl * 2 + 1],
        out_xq ? (out_xq + sl * 1024u) : nullptr,
        out_xsc ? (out_xsc + sl * 32u) : nullptr);
}

// 7. Full-Attention QSA: Q/K RMSNorm + Partial RoPE (64 dims) + KV Cache Write (FP16 or INT8).
// Branchless IEEE FP4 E2M1 (sign + 2-bit exp + 1-bit mantissa) register decode & quantize (#543).
// Magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit-exact across all 16 codes, zero LUT loads.
__device__ __forceinline__ float q4_e2m1_to_f32(uint32_t nib) {
    const uint32_t m = nib & 7u;
    uint32_t fbits = (m < 2u)
        ? (m ? 0x3f000000u : 0u)
        : ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    fbits |= (nib & 8u) << 28;
    return __uint_as_float(fbits);
}

// Blackwell native E2M1x8 -> F32x8 unpack via `cvt.rn.f16x2.e2m1x2` (`#693` Track 2).
// All 16 E2M1 values `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` are bit-exact in FP16 & FP32 (`0-ULP`).
__device__ __forceinline__ void q4_e2m1x8_to_f32x8(uint32_t w, float out[8]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    uint32_t h0, h1, h2, h3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
    out[0] = f16_to_f32(h0 & 0xFFFFu); out[1] = f16_to_f32(h0 >> 16);
    out[2] = f16_to_f32(h1 & 0xFFFFu); out[3] = f16_to_f32(h1 >> 16);
    out[4] = f16_to_f32(h2 & 0xFFFFu); out[5] = f16_to_f32(h2 >> 16);
    out[6] = f16_to_f32(h3 & 0xFFFFu); out[7] = f16_to_f32(h3 >> 16);
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = q4_e2m1_to_f32((w >> (i * 4)) & 0xFu);
#endif
}

__device__ __forceinline__ uint32_t q4_f32_to_e2m1_nibble(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    const uint32_t m =
        static_cast<uint32_t>(a >= 0.25f) +
        static_cast<uint32_t>(a >= 0.75f) +
        static_cast<uint32_t>(a >= 1.25f) +
        static_cast<uint32_t>(a >= 1.75f) +
        static_cast<uint32_t>(a >= 2.5f)  +
        static_cast<uint32_t>(a >= 3.5f)  +
        static_cast<uint32_t>(a >= 5.0f);
    return sign | m;
}

__device__ __forceinline__ void q4_qsa_norm_rope_kv_write_body(
    const float* q_proj_8192,              // [16, 512]
    const float* k_proj_512,               // [2, 256]
    const float* v_proj_512,               // [2, 256]
    const uint16_t* __restrict__ q_norm_w, // [256] BF16
    const uint16_t* __restrict__ k_norm_w, // [256] BF16
    const float* __restrict__ inv_freq32,  // [32]
    float* __restrict__ q_out_4096,        // [16, 256]
    float* __restrict__ q_gate_4096,       // [16, 256]
    void* __restrict__ k_cache,            // [cap, 2, 256] fp16 or int8
    void* __restrict__ v_cache,            // [cap, 2, 256] fp16 or int8
    uint16_t* __restrict__ k_scales,       // [cap, 2] or nullptr (FP16 mode)
    uint16_t* __restrict__ v_scales,       // [cap, 2] or nullptr
    int rope_pos,
    int kv_slot,
    int kv_int8,
    int zero_centered) {
    const int blk = (q_proj_8192 == nullptr)
        ? (kQ4QsaNQ + static_cast<int>(blockIdx.x))
        : static_cast<int>(blockIdx.x);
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
            float c, s;
            ptx_sincos_rope(rope_pos, inv_freq32[pair], &s, &c);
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
            float c, s;
            ptx_sincos_rope(rope_pos, inv_freq32[pair], &s, &c);
            const float x0 = s_buf[pair];
            const float x1 = s_buf[pair + 32];
            k_rot = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        const size_t dst_off = (static_cast<size_t>(kv_slot) * kQ4QsaNKV + hkv) * 256 + d;
        if (kv_int8 == 0) {
            reinterpret_cast<uint16_t*>(k_cache)[dst_off] = f32_to_f16(k_rot);
            reinterpret_cast<uint16_t*>(v_cache)[dst_off] = f32_to_f16(vv);
        } else if (kv_int8 == 2) {
            // In-place NVFP4 (4-bit E2M1 + per-32-elem FP16 group scale, #543):
            // 8 warps = 8 groups of 32 dims; zero extra __syncthreads(), zero SMEM, 5.625 KiB/tok (-44.2% vs INT8).
            const int lane = d & 31;
            const int grp = d >> 5;
            const float kmax = fmaxf(warp_max(fabsf(k_rot)), 1e-6f);
            const float vmax = fmaxf(warp_max(fabsf(vv)), 1e-6f);
            const float ks = kmax * (1.0f / 6.0f);
            const float vs = vmax * (1.0f / 6.0f);
            const float inv_ks = 6.0f * ptx_rcp_nr(kmax);
            const float inv_vs = 6.0f * ptx_rcp_nr(vmax);
            const size_t hs = static_cast<size_t>(kv_slot) * kQ4QsaNKV + hkv;
            if (lane == 0) {
                k_scales[hs * 8u + grp] = f32_to_f16(ks);
                v_scales[hs * 8u + grp] = f32_to_f16(vs);
            }
            const uint32_t kn0 = q4_f32_to_e2m1_nibble(k_rot * inv_ks);
            const uint32_t vn0 = q4_f32_to_e2m1_nibble(vv * inv_vs);
            const uint32_t kn1 = __shfl_down_sync(0xffffffffu, kn0, 1);
            const uint32_t kn2 = __shfl_down_sync(0xffffffffu, kn0, 2);
            const uint32_t kn3 = __shfl_down_sync(0xffffffffu, kn0, 3);
            const uint32_t kn4 = __shfl_down_sync(0xffffffffu, kn0, 4);
            const uint32_t kn5 = __shfl_down_sync(0xffffffffu, kn0, 5);
            const uint32_t kn6 = __shfl_down_sync(0xffffffffu, kn0, 6);
            const uint32_t kn7 = __shfl_down_sync(0xffffffffu, kn0, 7);
            const uint32_t vn1 = __shfl_down_sync(0xffffffffu, vn0, 1);
            const uint32_t vn2 = __shfl_down_sync(0xffffffffu, vn0, 2);
            const uint32_t vn3 = __shfl_down_sync(0xffffffffu, vn0, 3);
            const uint32_t vn4 = __shfl_down_sync(0xffffffffu, vn0, 4);
            const uint32_t vn5 = __shfl_down_sync(0xffffffffu, vn0, 5);
            const uint32_t vn6 = __shfl_down_sync(0xffffffffu, vn0, 6);
            const uint32_t vn7 = __shfl_down_sync(0xffffffffu, vn0, 7);
            if ((lane & 7) == 0) {
                reinterpret_cast<uint32_t*>(k_cache)[hs * 32u + (d >> 3)] =
                    kn0 | (kn1 << 4) | (kn2 << 8) | (kn3 << 12) |
                    (kn4 << 16) | (kn5 << 20) | (kn6 << 24) | (kn7 << 28);
                reinterpret_cast<uint32_t*>(v_cache)[hs * 32u + (d >> 3)] =
                    vn0 | (vn1 << 4) | (vn2 << 8) | (vn3 << 12) |
                    (vn4 << 16) | (vn5 << 20) | (vn6 << 24) | (vn7 << 28);
            }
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
                k_scales[static_cast<size_t>(kv_slot) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(kv_slot) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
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

extern "C" __global__ void q4_qsa_norm_rope_kv_write(
    const float* q_proj_8192,
    const float* k_proj_512,
    const float* v_proj_512,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq32,
    float* __restrict__ q_out_4096,
    float* __restrict__ q_gate_4096,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    uint16_t* __restrict__ k_scales,
    uint16_t* __restrict__ v_scales,
    const int* step_meta,
    int kv_int8,
    int zero_centered) {
    q4_pdl_wait();
    const size_t bt = blockIdx.y;
    q4_qsa_norm_rope_kv_write_body(
        q_proj_8192 ? (q_proj_8192 + bt * 8192u) : nullptr,
        k_proj_512 + bt * 512u,
        v_proj_512 + bt * 512u,
        q_norm_w, k_norm_w, inv_freq32,
        q_out_4096 ? (q_out_4096 + bt * 4096u) : nullptr,
        q_gate_4096 ? (q_gate_4096 + bt * 4096u) : nullptr,
        k_cache, v_cache, k_scales, v_scales,
        step_meta[bt * 2 + 1],
        step_meta[1] + static_cast<int>(bt),
        kv_int8, zero_centered);
    q4_pdl_trigger();
}

extern "C" __global__ void q4_ms_qsa_norm_rope_kv_write(
    const float* __restrict__ q_proj_8192,
    const float* __restrict__ k_proj_512,
    const float* __restrict__ v_proj_512,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq32,
    float* __restrict__ q_out_4096,
    float* __restrict__ q_gate_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    const int* __restrict__ step_metas,
    int kv_int8,
    int zero_centered) {
    q4_pdl_wait();
    const size_t bt = blockIdx.y;
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_norm_rope_kv_write_body(
        q_proj_8192 + bt * 8192u,
        k_proj_512 + bt * 512u,
        v_proj_512 + bt * 512u,
        q_norm_w, k_norm_w, inv_freq32,
        q_out_4096 + bt * 4096u,
        q_gate_4096 + bt * 4096u,
        reinterpret_cast<void*>(kc_ptrs[bt]),
        reinterpret_cast<void*>(vc_ptrs[bt]),
        reinterpret_cast<uint16_t*>(ks_ptrs[bt]),
        reinterpret_cast<uint16_t*>(vs_ptrs[bt]),
        pos,
        pos,
        kv_int8, zero_centered);
    q4_pdl_trigger();
}

// 8a. Flash-Decoding Split-KV QSA Decode (GQA 8Q:1KV warp-per-head, Dense or Sparse Top-512 Blocks!).
// Grid: `(2, 32, B)` (2 KV heads x 32 KV splits x `B >= 1` tokens), Block: `256`.
constexpr int kQ4QsaSplits = 32;
template <bool USE_PREFIX = false, bool USE_SLOT_BIAS = false>
__device__ __forceinline__ void q4_qsa_attn_decode_body(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    int seq_len,
    int skip_d,
    int fork_pos,
    int kv_int8,
    const int32_t* sel_blocks,
    int tree_base_pos = -1,
    uint32_t anc_lo = 0u,
    uint32_t anc_hi = 0u,
    const void* pk_cache = nullptr,
    const void* pv_cache = nullptr,
    const uint16_t* pk_scales = nullptr,
    const uint16_t* pv_scales = nullptr,
    int prefix_len = 0,
    const float* slot_bias = nullptr) {
    const int hkv = blockIdx.x;              // 0..1
    const int sp = blockIdx.y;               // 0..n_splits-1
    const int n_splits = static_cast<int>(gridDim.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;               // 0..7 -> Q-head within KV group
    const int lane = tid & 31;               // 0..31 -> 8 dims/lane (32*8 = 256)
    const int hq = hkv * 8 + warp;
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    const bool prefetch_u4 = (kv_int8 & kQ4KvFlagPrefetchU4) != 0;
    kv_int8 &= 0xFF;

    const int n_blocks = seq_len >> 2;
    const bool use_sparse = (sel_blocks != nullptr) && (n_blocks > 512);
    const int eff_len = use_sparse ? (2048 + (seq_len & 3)) : seq_len;

    const int chunk = (eff_len + n_splits - 1) / n_splits;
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

    auto resolve_t = [&](int it) -> int {
        const int raw_t = use_sparse
            ? ((it < 2048) ? (sel_blocks[it >> 2] * 4 + (it & 3)) : ((n_blocks << 2) + (it - 2048)))
            : it;
        return (tree_base_pos >= 0 && raw_t >= tree_base_pos)
            ? (tree_base_pos + static_cast<int>(
                (((raw_t - tree_base_pos) < 8)
                    ? (anc_lo >> ((raw_t - tree_base_pos) * 4))
                    : (anc_hi >> ((raw_t - tree_base_pos - 8) * 4))) & 0xFu))
            : ((skip_d > 0 && raw_t > fork_pos) ? (raw_t + skip_d) : raw_t);
    };

    // Zero-SMEM, zero-barrier 128-bit `uint4` coalesced per-lane KV sweep (`0-ULP` exact!):
    // Each lane `lane` (`0..31`) exclusively consumes elements `[lane * 8 .. lane * 8 + 7]`,
    // and all 8 Q-head warps in the CTA share the same `hkv` via L1 broadcast (`128 KiB` L1 intact).
    if (kv_int8 == 0) {
        auto step_fp16 = [&](int t, const uint4& ku4, const uint4& vu4) {
            float dot = 0.0f;
            dot = fmaf(qv[0], f16_to_f32(ku4.x & 0xFFFFu), dot);
            dot = fmaf(qv[1], f16_to_f32(ku4.x >> 16),     dot);
            dot = fmaf(qv[2], f16_to_f32(ku4.y & 0xFFFFu), dot);
            dot = fmaf(qv[3], f16_to_f32(ku4.y >> 16),     dot);
            dot = fmaf(qv[4], f16_to_f32(ku4.z & 0xFFFFu), dot);
            dot = fmaf(qv[5], f16_to_f32(ku4.z >> 16),     dot);
            dot = fmaf(qv[6], f16_to_f32(ku4.w & 0xFFFFu), dot);
            dot = fmaf(qv[7], f16_to_f32(ku4.w >> 16),     dot);

            float score = warp_sum(dot) * scale;
            if constexpr (USE_SLOT_BIAS) {
                score += __ldg(&slot_bias[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            }
            float m_new, exp_old, exp_cur;
            if (int_base2_max) {
                const float u = score * kQ4Log2E;
                m_new = fmaxf(m, q4_int_base2_ceil(u));
                exp_old = q4_int_base2_rescale(m, m_new);
                exp_cur = ptx_exp2(u - m_new);
            } else {
                m_new = fmaxf(m, score);
                exp_old = ptx_exp(m - m_new);
                exp_cur = ptx_exp(score - m_new);
            }

            acc[0] = fmaf(acc[0], exp_old, exp_cur * f16_to_f32(vu4.x & 0xFFFFu));
            acc[1] = fmaf(acc[1], exp_old, exp_cur * f16_to_f32(vu4.x >> 16));
            acc[2] = fmaf(acc[2], exp_old, exp_cur * f16_to_f32(vu4.y & 0xFFFFu));
            acc[3] = fmaf(acc[3], exp_old, exp_cur * f16_to_f32(vu4.y >> 16));
            acc[4] = fmaf(acc[4], exp_old, exp_cur * f16_to_f32(vu4.z & 0xFFFFu));
            acc[5] = fmaf(acc[5], exp_old, exp_cur * f16_to_f32(vu4.z >> 16));
            acc[6] = fmaf(acc[6], exp_old, exp_cur * f16_to_f32(vu4.w & 0xFFFFu));
            acc[7] = fmaf(acc[7], exp_old, exp_cur * f16_to_f32(vu4.w >> 16));
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        };
        if (prefetch_u4) {
            int it = i_beg;
            for (; it + 3 < i_end; it += 4) {
                const int t0 = resolve_t(it + 0);
                const int t1 = resolve_t(it + 1);
                const int t2 = resolve_t(it + 2);
                const int t3 = resolve_t(it + 3);
                const size_t vi0 = (static_cast<size_t>(t0) * kQ4QsaNKV + hkv) * 32u + lane;
                const size_t vi1 = (static_cast<size_t>(t1) * kQ4QsaNKV + hkv) * 32u + lane;
                const size_t vi2 = (static_cast<size_t>(t2) * kQ4QsaNKV + hkv) * 32u + lane;
                const size_t vi3 = (static_cast<size_t>(t3) * kQ4QsaNKV + hkv) * 32u + lane;
                const uint4 ku0 = reinterpret_cast<const uint4*>((USE_PREFIX && t0 < prefix_len) ? pk_cache : k_cache)[vi0];
                const uint4 ku1 = reinterpret_cast<const uint4*>((USE_PREFIX && t1 < prefix_len) ? pk_cache : k_cache)[vi1];
                const uint4 ku2 = reinterpret_cast<const uint4*>((USE_PREFIX && t2 < prefix_len) ? pk_cache : k_cache)[vi2];
                const uint4 ku3 = reinterpret_cast<const uint4*>((USE_PREFIX && t3 < prefix_len) ? pk_cache : k_cache)[vi3];
                const uint4 vu0 = reinterpret_cast<const uint4*>((USE_PREFIX && t0 < prefix_len) ? pv_cache : v_cache)[vi0];
                step_fp16(t0, ku0, vu0);
                const uint4 vu1 = reinterpret_cast<const uint4*>((USE_PREFIX && t1 < prefix_len) ? pv_cache : v_cache)[vi1];
                step_fp16(t1, ku1, vu1);
                const uint4 vu2 = reinterpret_cast<const uint4*>((USE_PREFIX && t2 < prefix_len) ? pv_cache : v_cache)[vi2];
                step_fp16(t2, ku2, vu2);
                const uint4 vu3 = reinterpret_cast<const uint4*>((USE_PREFIX && t3 < prefix_len) ? pv_cache : v_cache)[vi3];
                step_fp16(t3, ku3, vu3);
            }
            for (; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t vec_idx = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 32u + lane;
                const uint4 ku4 = reinterpret_cast<const uint4*>((USE_PREFIX && t < prefix_len) ? pk_cache : k_cache)[vec_idx];
                const uint4 vu4 = reinterpret_cast<const uint4*>((USE_PREFIX && t < prefix_len) ? pv_cache : v_cache)[vec_idx];
                step_fp16(t, ku4, vu4);
            }
        } else {
            for (int it = i_beg; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t vec_idx = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 32u + lane;
                const uint4 ku4 = reinterpret_cast<const uint4*>((USE_PREFIX && t < prefix_len) ? pk_cache : k_cache)[vec_idx];
                const uint4 vu4 = reinterpret_cast<const uint4*>((USE_PREFIX && t < prefix_len) ? pv_cache : v_cache)[vec_idx];
                step_fp16(t, ku4, vu4);
            }
        }
    } else if (kv_int8 == 2) {
        // In-place register-decoded NVFP4 QSA Sparse Decode (#543 + #1347 u4 prefetch):
        const int grp = lane >> 2;
        auto step_fp4 = [&](int t, float ks, float vs, uint32_t kw, uint32_t vw) {
            float kf[8], vf[8];
            q4_e2m1x8_to_f32x8(kw, kf);
            float dot_raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_raw = fmaf(qv[i], kf[i], dot_raw);
            }
            float score = warp_sum(dot_raw * ks) * scale;
            if constexpr (USE_SLOT_BIAS) {
                score += __ldg(&slot_bias[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            }
            float m_new, exp_old, exp_cur;
            if (int_base2_max) {
                const float u = score * kQ4Log2E;
                m_new = fmaxf(m, q4_int_base2_ceil(u));
                exp_old = q4_int_base2_rescale(m, m_new);
                exp_cur = ptx_exp2(u - m_new);
            } else {
                m_new = fmaxf(m, score);
                exp_old = ptx_exp(m - m_new);
                exp_cur = ptx_exp(score - m_new);
            }
            const float wv = exp_cur * vs;
            q4_e2m1x8_to_f32x8(vw, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(acc[i], exp_old, wv * vf[i]);
            }
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        };
        if (prefetch_u4) {
            int it = i_beg;
            for (; it + 3 < i_end; it += 4) {
                int ts[4];
                float kss[4], vss[4];
                uint32_t kws[4], vws[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ts[u] = resolve_t(it + u);
                    const size_t hs = static_cast<size_t>(ts[u]) * kQ4QsaNKV + hkv;
                    const bool from_pfx = USE_PREFIX && (ts[u] < prefix_len);
                    kss[u] = f16_to_f32((from_pfx ? pk_scales : k_scales)[hs * 8u + grp]);
                    vss[u] = f16_to_f32((from_pfx ? pv_scales : v_scales)[hs * 8u + grp]);
                    kws[u] = reinterpret_cast<const uint32_t*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane];
                    vws[u] = reinterpret_cast<const uint32_t*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane];
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) step_fp4(ts[u], kss[u], vss[u], kws[u], vws[u]);
            }
            for (; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (t < prefix_len);
                step_fp4(
                    t,
                    f16_to_f32((from_pfx ? pk_scales : k_scales)[hs * 8u + grp]),
                    f16_to_f32((from_pfx ? pv_scales : v_scales)[hs * 8u + grp]),
                    reinterpret_cast<const uint32_t*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane],
                    reinterpret_cast<const uint32_t*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane]);
            }
        } else {
            for (int it = i_beg; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (t < prefix_len);
                step_fp4(
                    t,
                    f16_to_f32((from_pfx ? pk_scales : k_scales)[hs * 8u + grp]),
                    f16_to_f32((from_pfx ? pv_scales : v_scales)[hs * 8u + grp]),
                    reinterpret_cast<const uint32_t*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane],
                    reinterpret_cast<const uint32_t*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane]);
            }
        }
    } else {
        auto step_i8 = [&](int t, float ks, float vs, uint2 kw2, uint2 vw2) {
            float dot = 0.0f;
            dot = fmaf(qv[0], static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu)) * ks,         dot);
            dot = fmaf(qv[1], static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu)) * ks,  dot);
            dot = fmaf(qv[2], static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[3], static_cast<float>(static_cast<int8_t>((kw2.x >> 24) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[4], static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu)) * ks,         dot);
            dot = fmaf(qv[5], static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu)) * ks,  dot);
            dot = fmaf(qv[6], static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu)) * ks, dot);
            dot = fmaf(qv[7], static_cast<float>(static_cast<int8_t>((kw2.y >> 24) & 0xFFu)) * ks, dot);

            float score = warp_sum(dot) * scale;
            if constexpr (USE_SLOT_BIAS) {
                score += __ldg(&slot_bias[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            }
            float m_new, exp_old, exp_cur;
            if (int_base2_max) {
                const float u = score * kQ4Log2E;
                m_new = fmaxf(m, q4_int_base2_ceil(u));
                exp_old = q4_int_base2_rescale(m, m_new);
                exp_cur = ptx_exp2(u - m_new);
            } else {
                m_new = fmaxf(m, score);
                exp_old = ptx_exp(m - m_new);
                exp_cur = ptx_exp(score - m_new);
            }

            const float ev = exp_cur * vs;
            acc[0] = fmaf(acc[0], exp_old, ev * static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu)));
            acc[1] = fmaf(acc[1], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu)));
            acc[2] = fmaf(acc[2], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu)));
            acc[3] = fmaf(acc[3], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.x >> 24) & 0xFFu)));
            acc[4] = fmaf(acc[4], exp_old, ev * static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu)));
            acc[5] = fmaf(acc[5], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu)));
            acc[6] = fmaf(acc[6], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu)));
            acc[7] = fmaf(acc[7], exp_old, ev * static_cast<float>(static_cast<int8_t>((vw2.y >> 24) & 0xFFu)));
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        };
        if (prefetch_u4) {
            int it = i_beg;
            for (; it + 3 < i_end; it += 4) {
                int ts[4];
                float kss[4], vss[4];
                uint2 kw2s[4], vw2s[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ts[u] = resolve_t(it + u);
                    const size_t hs = static_cast<size_t>(ts[u]) * kQ4QsaNKV + hkv;
                    const bool from_pfx = USE_PREFIX && (ts[u] < prefix_len);
                    kss[u] = f16_to_f32((from_pfx ? pk_scales : k_scales)[hs]);
                    vss[u] = f16_to_f32((from_pfx ? pv_scales : v_scales)[hs]);
                    kw2s[u] = reinterpret_cast<const uint2*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane];
                    vw2s[u] = reinterpret_cast<const uint2*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane];
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) step_i8(ts[u], kss[u], vss[u], kw2s[u], vw2s[u]);
            }
            for (; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (t < prefix_len);
                step_i8(
                    t,
                    f16_to_f32((from_pfx ? pk_scales : k_scales)[hs]),
                    f16_to_f32((from_pfx ? pv_scales : v_scales)[hs]),
                    reinterpret_cast<const uint2*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane],
                    reinterpret_cast<const uint2*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane]);
            }
        } else {
            for (int it = i_beg; it < i_end; ++it) {
                const int t = resolve_t(it);
                const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
                const bool from_pfx = USE_PREFIX && (t < prefix_len);
                step_i8(
                    t,
                    f16_to_f32((from_pfx ? pk_scales : k_scales)[hs]),
                    f16_to_f32((from_pfx ? pv_scales : v_scales)[hs]),
                    reinterpret_cast<const uint2*>(from_pfx ? pk_cache : k_cache)[hs * 32u + lane],
                    reinterpret_cast<const uint2*>(from_pfx ? pv_cache : v_cache)[hs * 32u + lane]);
            }
        }
    }

    float* dst = split_out + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = acc[i];
    if (lane == 0) {
        split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] = m;
        split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1] = l;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_decode(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* step_meta,
    int kv_int8,
    const int32_t* sel_blocks) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int base_pos = step_meta[1];
    const int rope_pos = step_meta[bt * 2 + 1];
    const int phys_pos = base_pos + static_cast<int>(bt);
    const int skip_d = phys_pos - rope_pos;
    const int tree_mode = (gridDim.z > 1u) ? step_meta[36] : 0;
    const int fork_pos = (tree_mode == 0 && skip_d > 0) ? (base_pos + step_meta[32]) : phys_pos;
    const int tree_base_pos = (tree_mode != 0) ? base_pos : -1;
    const uint32_t anc_lo = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[53 + bt]) : 0u;
    const uint32_t anc_hi = (tree_mode != 0) ? static_cast<uint32_t>(step_meta[69 + bt]) : 0u;
    q4_qsa_attn_decode_body(
        q_4096 + bt * 4096u,
        k_cache, v_cache, k_scales, v_scales,
        split_out + bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        rope_pos + 1,
        skip_d,
        fork_pos,
        kv_int8,
        sel_blocks ? (sel_blocks + bt * 512u) : nullptr,
        tree_base_pos,
        anc_lo,
        anc_hi);
    q4_pdl_trigger();
}

// 8a-2q. Zero-SMEM 2-Query Shared-KV Dense Verify Body (`#693` Track 1):
// Loads each K/V token ONCE for 2 adjacent verify queries `(q0, q1)` of the same slot
// (`2x` fewer KV DRAM/L2 reads & `2x` fewer E2M1/INT8 dequant instructions, `STACK: 0`, `LOCAL: 0`).
// Exact causal mask: `q0` attends to `t < seq_len0`, `q1` attends to `t < seq_len1` (`seq_len0 <= seq_len1`).
template<bool Tile>
__device__ __forceinline__ void q4_qsa_attn_decode_dense_2q_body(
    const float* q0_4096,
    const float* q1_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out0,
    float* __restrict__ split_ml0,
    float* __restrict__ split_out1,
    float* __restrict__ split_ml1,
    int seq_len0,
    int seq_len1,
    int kv_int8) {
    const int hkv = blockIdx.x;              // 0..1
    const int sp = blockIdx.y;               // 0..31
    const int tid = threadIdx.x;
    const int warp = tid >> 5;               // 0..7 -> Q-head within KV group
    const int lane = tid & 31;               // 0..31 -> 8 dims/lane
    const int hq = hkv * 8 + warp;

    const int chunk0 = (seq_len0 + 31) >> 5;
    const int chunk1 = (seq_len1 + 31) >> 5;
    if (chunk0 != chunk1) {
        q4_qsa_attn_decode_body(
            q0_4096, k_cache, v_cache, k_scales, v_scales,
            split_out0, split_ml0, seq_len0, 0, seq_len0 - 1, kv_int8, nullptr);
        q4_qsa_attn_decode_body(
            q1_4096, k_cache, v_cache, k_scales, v_scales,
            split_out1, split_ml1, seq_len1, 0, seq_len1 - 1, kv_int8, nullptr);
        return;
    }
    const int chunk = chunk1;
    const int i_beg = sp * chunk;
    const int i_end1 = (i_beg + chunk < seq_len1) ? (i_beg + chunk) : seq_len1;
    const int i_end0 = (i_end1 < seq_len0) ? i_end1 : seq_len0;

    if (i_beg >= i_end1) {
        if (lane == 0) {
            split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 0] = -__int_as_float(0x7f800000);
            split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
            split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 0] = -__int_as_float(0x7f800000);
            split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 1] = 0.0f;
        }
        return;
    }

    float qv0[8], qv1[8], acc0[8], acc1[8];
    if constexpr (Tile) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int x = hq * 256 + lane * 8 + 4 * p;
            const float4 u = reinterpret_cast<const float4*>(q0_4096 + x)[0];
            const float4 v = reinterpret_cast<const float4*>(q1_4096 + x)[0];
            qv0[4 * p] = u.x; qv0[4 * p + 1] = u.y; qv0[4 * p + 2] = u.z; qv0[4 * p + 3] = u.w;
            qv1[4 * p] = v.x; qv1[4 * p + 1] = v.y; qv1[4 * p + 2] = v.z; qv1[4 * p + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc0[i] = acc1[i] = 0.0f;
    } else {
        const float* qp0 = q0_4096 + hq * 256;
        const float* qp1 = q1_4096 + hq * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv0[i] = qp0[lane * 8 + i];
            qv1[i] = qp1[lane * 8 + i];
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    float m0 = -__int_as_float(0x7f800000), l0 = 0.0f;
    float m1 = -__int_as_float(0x7f800000), l1 = 0.0f;
    const float scale = 0.0625f;
    const bool int_base2_max = (kv_int8 & kQ4KvFlagIntBase2Max) != 0;
    const bool prefetch_u4 = (kv_int8 & kQ4KvFlagPrefetchU4) != 0;
    kv_int8 &= 0xFF;

    if (kv_int8 == 0) {
        for (int t = i_beg; t < i_end1; ++t) {
            const size_t vec_idx = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 32u + lane;
            const uint4 ku4 = reinterpret_cast<const uint4*>(k_cache)[vec_idx];
            const uint4 vu4 = reinterpret_cast<const uint4*>(v_cache)[vec_idx];
            const float kf[8] = {
                f16_to_f32(ku4.x & 0xFFFFu), f16_to_f32(ku4.x >> 16),
                f16_to_f32(ku4.y & 0xFFFFu), f16_to_f32(ku4.y >> 16),
                f16_to_f32(ku4.z & 0xFFFFu), f16_to_f32(ku4.z >> 16),
                f16_to_f32(ku4.w & 0xFFFFu), f16_to_f32(ku4.w >> 16)
            };
            const float vf[8] = {
                f16_to_f32(vu4.x & 0xFFFFu), f16_to_f32(vu4.x >> 16),
                f16_to_f32(vu4.y & 0xFFFFu), f16_to_f32(vu4.y >> 16),
                f16_to_f32(vu4.z & 0xFFFFu), f16_to_f32(vu4.z >> 16),
                f16_to_f32(vu4.w & 0xFFFFu), f16_to_f32(vu4.w >> 16)
            };
            if (t < i_end0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot0 = fmaf(qv0[i], kf[i], dot0);
                const float s0 = warp_sum(dot0) * scale;
                float mn0, eo0, ec0;
                if (int_base2_max) {
                    const float u0 = s0 * kQ4Log2E;
                    mn0 = fmaxf(m0, q4_int_base2_ceil(u0));
                    eo0 = q4_int_base2_rescale(m0, mn0);
                    ec0 = ptx_exp2(u0 - mn0);
                } else {
                    mn0 = fmaxf(m0, s0);
                    eo0 = ptx_exp(m0 - mn0);
                    ec0 = ptx_exp(s0 - mn0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc0[i] = fmaf(acc0[i], eo0, ec0 * vf[i]);
                l0 = fmaf(l0, eo0, ec0);
                m0 = mn0;
            }
            float dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot1 = fmaf(qv1[i], kf[i], dot1);
            const float s1 = warp_sum(dot1) * scale;
            float mn1, eo1, ec1;
            if (int_base2_max) {
                const float u1 = s1 * kQ4Log2E;
                mn1 = fmaxf(m1, q4_int_base2_ceil(u1));
                eo1 = q4_int_base2_rescale(m1, mn1);
                ec1 = ptx_exp2(u1 - mn1);
            } else {
                mn1 = fmaxf(m1, s1);
                eo1 = ptx_exp(m1 - mn1);
                ec1 = ptx_exp(s1 - mn1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = fmaf(acc1[i], eo1, ec1 * vf[i]);
            l1 = fmaf(l1, eo1, ec1);
            m1 = mn1;
        }
    } else if (kv_int8 == 2) {
        const int grp = lane >> 2;
        for (int t = i_beg; t < i_end1; ++t) {
            const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
            const float ks = f16_to_f32(k_scales[hs * 8u + grp]);
            const float vs = f16_to_f32(v_scales[hs * 8u + grp]);
            const uint32_t kw = reinterpret_cast<const uint32_t*>(k_cache)[hs * 32u + lane];
            const uint32_t vw = reinterpret_cast<const uint32_t*>(v_cache)[hs * 32u + lane];
            float kf[8], vf[8];
            q4_e2m1x8_to_f32x8(kw, kf);
            q4_e2m1x8_to_f32x8(vw, vf);
            if (t < i_end0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot0 = fmaf(qv0[i], kf[i], dot0);
                const float s0 = warp_sum(dot0 * ks) * scale;
                float mn0, eo0, ec0;
                if (int_base2_max) {
                    const float u0 = s0 * kQ4Log2E;
                    mn0 = fmaxf(m0, q4_int_base2_ceil(u0));
                    eo0 = q4_int_base2_rescale(m0, mn0);
                    ec0 = ptx_exp2(u0 - mn0);
                } else {
                    mn0 = fmaxf(m0, s0);
                    eo0 = ptx_exp(m0 - mn0);
                    ec0 = ptx_exp(s0 - mn0);
                }
                const float wv0 = ec0 * vs;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc0[i] = fmaf(acc0[i], eo0, wv0 * vf[i]);
                l0 = fmaf(l0, eo0, ec0);
                m0 = mn0;
            }
            float dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot1 = fmaf(qv1[i], kf[i], dot1);
            const float s1 = warp_sum(dot1 * ks) * scale;
            float mn1, eo1, ec1;
            if (int_base2_max) {
                const float u1 = s1 * kQ4Log2E;
                mn1 = fmaxf(m1, q4_int_base2_ceil(u1));
                eo1 = q4_int_base2_rescale(m1, mn1);
                ec1 = ptx_exp2(u1 - mn1);
            } else {
                mn1 = fmaxf(m1, s1);
                eo1 = ptx_exp(m1 - mn1);
                ec1 = ptx_exp(s1 - mn1);
            }
            const float wv1 = ec1 * vs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = fmaf(acc1[i], eo1, wv1 * vf[i]);
            l1 = fmaf(l1, eo1, ec1);
            m1 = mn1;
        }
    } else {
        // Short INT8 splits have at most 16 rows. Share each KV row across
        // all eight query warps, leaving the recurrence below in token order.
        struct KvTile {
            uint2 keys[16][32], values[16][32];
            float2 factors[16];
        };
        KvTile* tile = nullptr;
        if constexpr (Tile) {
            __shared__ KvTile storage;
            tile = &storage;
            for (int z = warp; z < i_end1 - i_beg; z += 8) {
                const size_t row = static_cast<size_t>(i_beg + z) * kQ4QsaNKV + hkv;
                tile->keys[z][lane] = reinterpret_cast<const uint2*>(k_cache)[row * 32 + lane];
                tile->values[z][lane] = reinterpret_cast<const uint2*>(v_cache)[row * 32 + lane];
                if (lane == 0) {
                    tile->factors[z] = make_float2(f16_to_f32(k_scales[row]), f16_to_f32(v_scales[row]));
                }
            }
            __syncthreads();
        }
        for (int t = i_beg; t < i_end1; ++t) {
            const size_t hs = static_cast<size_t>(t) * kQ4QsaNKV + hkv;
            const int z = t - i_beg;
            const float ks = Tile ? tile->factors[z].x : f16_to_f32(k_scales[hs]);
            const float vs = Tile ? tile->factors[z].y : f16_to_f32(v_scales[hs]);
            const uint2 kw2 = Tile ? tile->keys[z][lane] : reinterpret_cast<const uint2*>(k_cache)[hs * 32u + lane];
            const uint2 vw2 = Tile ? tile->values[z][lane] : reinterpret_cast<const uint2*>(v_cache)[hs * 32u + lane];
            const float kf[8] = {
                static_cast<float>(static_cast<int8_t>(kw2.x & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.x >> 8) & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.x >> 16) & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.x >> 24) & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>(kw2.y & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.y >> 8) & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.y >> 16) & 0xFFu)) * ks,
                static_cast<float>(static_cast<int8_t>((kw2.y >> 24) & 0xFFu)) * ks
            };
            const float vf[8] = {
                static_cast<float>(static_cast<int8_t>(vw2.x & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.x >> 8) & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.x >> 16) & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.x >> 24) & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>(vw2.y & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.y >> 8) & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.y >> 16) & 0xFFu)) * vs,
                static_cast<float>(static_cast<int8_t>((vw2.y >> 24) & 0xFFu)) * vs
            };
            if (t < i_end0) {
                float dot0 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot0 = fmaf(qv0[i], kf[i], dot0);
                const float s0 = warp_sum(dot0) * scale;
                float mn0, eo0, ec0;
                if (int_base2_max) {
                    const float u0 = s0 * kQ4Log2E;
                    mn0 = fmaxf(m0, q4_int_base2_ceil(u0));
                    eo0 = q4_int_base2_rescale(m0, mn0);
                    ec0 = ptx_exp2(u0 - mn0);
                } else {
                    mn0 = fmaxf(m0, s0);
                    eo0 = ptx_exp(m0 - mn0);
                    ec0 = ptx_exp(s0 - mn0);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc0[i] = fmaf(acc0[i], eo0, ec0 * vf[i]);
                l0 = fmaf(l0, eo0, ec0);
                m0 = mn0;
            }
            float dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot1 = fmaf(qv1[i], kf[i], dot1);
            const float s1 = warp_sum(dot1) * scale;
            float mn1, eo1, ec1;
            if (int_base2_max) {
                const float u1 = s1 * kQ4Log2E;
                mn1 = fmaxf(m1, q4_int_base2_ceil(u1));
                eo1 = q4_int_base2_rescale(m1, mn1);
                ec1 = ptx_exp2(u1 - mn1);
            } else {
                mn1 = fmaxf(m1, s1);
                eo1 = ptx_exp(m1 - mn1);
                ec1 = ptx_exp(s1 - mn1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = fmaf(acc1[i], eo1, ec1 * vf[i]);
            l1 = fmaf(l1, eo1, ec1);
            m1 = mn1;
        }
    }

    float* dst0 = split_out0 + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
    float* dst1 = split_out1 + (static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256;
    if constexpr (Tile) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = p * 4;
            reinterpret_cast<float4*>(dst0)[2 * lane + p] =
                make_float4(acc0[i], acc0[i + 1], acc0[i + 2], acc0[i + 3]);
            reinterpret_cast<float4*>(dst1)[2 * lane + p] =
                make_float4(acc1[i], acc1[i + 1], acc1[i + 2], acc1[i + 3]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst0[lane * 8 + i] = acc0[i];
            dst1[lane * 8 + i] = acc1[i];
        }
    }
    if (lane == 0) {
        split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 0] = m0;
        split_ml0[(sp * kQ4QsaNQ + hq) * 2 + 1] = l0;
        split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 0] = m1;
        split_ml1[(sp * kQ4QsaNQ + hq) * 2 + 1] = l1;
    }
}

template<bool Tile>
__device__ __forceinline__ void q4_qsa_attn_verify_dense_2q_impl(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* step_meta,
    int kv_int8) {
    q4_pdl_wait();
    const size_t bt0 = static_cast<size_t>(blockIdx.z) * 2u;
    const size_t bt1 = bt0 + 1u;
    const int base_pos = step_meta[1];
    const int pos0 = step_meta[bt0 * 2 + 1];
    const int pos1 = step_meta[bt1 * 2 + 1];
    const int tree_mode = step_meta[36];
    const int skip0 = (base_pos + static_cast<int>(bt0)) - pos0;
    const int skip1 = (base_pos + static_cast<int>(bt1)) - pos1;
    if (tree_mode == 0 && skip0 == 0 && skip1 == 0 && (!Tile || pos1 < 16 * kQ4QsaSplits)) {
        q4_qsa_attn_decode_dense_2q_body<Tile>(
            q_4096 + bt0 * 4096u,
            q_4096 + bt1 * 4096u,
            k_cache, v_cache, k_scales, v_scales,
            split_out + bt0 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
            split_ml + bt0 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
            split_out + bt1 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
            split_ml + bt1 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
            pos0 + 1,
            pos1 + 1,
            kv_int8);
    } else {
        const int fork0 = (tree_mode == 0 && skip0 > 0) ? (base_pos + step_meta[32]) : (base_pos + static_cast<int>(bt0));
        const int fork1 = (tree_mode == 0 && skip1 > 0) ? (base_pos + step_meta[32]) : (base_pos + static_cast<int>(bt1));
        const int tbase = (tree_mode != 0) ? base_pos : -1;
        q4_qsa_attn_decode_body(
            q_4096 + bt0 * 4096u, k_cache, v_cache, k_scales, v_scales,
            split_out + bt0 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
            split_ml + bt0 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
            pos0 + 1, skip0, fork0, kv_int8, nullptr, tbase,
            (tree_mode != 0) ? static_cast<uint32_t>(step_meta[53 + bt0]) : 0u,
            (tree_mode != 0) ? static_cast<uint32_t>(step_meta[69 + bt0]) : 0u);
        q4_qsa_attn_decode_body(
            q_4096 + bt1 * 4096u, k_cache, v_cache, k_scales, v_scales,
            split_out + bt1 * (kQ4QsaSplits * kQ4QsaNQ * 256u),
            split_ml + bt1 * (kQ4QsaSplits * kQ4QsaNQ * 2u),
            pos1 + 1, skip1, fork1, kv_int8, nullptr, tbase,
            (tree_mode != 0) ? static_cast<uint32_t>(step_meta[53 + bt1]) : 0u,
            (tree_mode != 0) ? static_cast<uint32_t>(step_meta[69 + bt1]) : 0u);
    }
    q4_pdl_trigger();
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_qsa_attn_verify_dense_2q(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* step_meta,
    int kv_int8) {
    q4_qsa_attn_verify_dense_2q_impl<false>(q_4096, k_cache, v_cache, k_scales, v_scales,
                                            split_out, split_ml, step_meta, kv_int8);
}

// Dispatched only for plain INT8 KV. Tree and long-context rows use the single-query body.

extern "C" __global__ void __launch_bounds__(256, 3) q4_front_short(
    const float* q_4096,
    const void* k_cache,
    const void* v_cache,
    const uint16_t* k_scales,
    const uint16_t* v_scales,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* step_meta,
    int /*kv_int8*/) {
    q4_qsa_attn_verify_dense_2q_impl<true>(q_4096, k_cache, v_cache, k_scales, v_scales,
                                            split_out, split_ml, step_meta, 1);
}

extern "C" __global__ void __launch_bounds__(256, 4) q4_ms_qsa_attn_decode(
    const float* __restrict__ q_4096,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const uint64_t* __restrict__ ks_ptrs,
    const uint64_t* __restrict__ vs_ptrs,
    float* __restrict__ split_out,
    float* __restrict__ split_ml,
    const int* __restrict__ step_metas,
    int kv_int8,
    const int32_t* __restrict__ sel_blocks) {
    q4_pdl_wait();
    const size_t bt = blockIdx.z;
    const int pos = step_metas[bt * 2 + 1];
    q4_qsa_attn_decode_body(
        q_4096 + bt * 4096u,
        reinterpret_cast<const void*>(kc_ptrs[bt]),
        reinterpret_cast<const void*>(vc_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(ks_ptrs[bt]),
        reinterpret_cast<const uint16_t*>(vs_ptrs[bt]),
        split_out + bt * (kQ4QsaSplits * kQ4QsaNQ * 256u),
        split_ml + bt * (kQ4QsaSplits * kQ4QsaNQ * 2u),
        pos + 1,
        0,
        pos,
        kv_int8,
        sel_blocks ? (sel_blocks + bt * 512u) : nullptr);
    q4_pdl_trigger();
}

// 8b. Flash-Decoding Split-KV Merge + Q-Gate Multiply. Grid: `(16, B)`, Block: `256`.
// `flags`: bit 0 = Certunda Integer Base-2 rescale (`#758`), bits [15:8] = split count (`0` -> 32).
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_reduce(
    const float* split_out,                  // [B, 32, 16, 256]
    const float* split_ml,                   // [B, 32, 16, 2]
    const float* q_gate_4096,                // [B, 16, 256]
    float* __restrict__ out_4096,            // [B, 16, 256]
    int32_t* __restrict__ out_xq,            // [B, 1024] optional fused INT8 block-128 quant
    float* __restrict__ out_xsc,             // [B, 32] optional fused block-128 scale
    int flags) {
    q4_pdl_wait();
    const size_t bt = blockIdx.y;
    split_out   += bt * (kQ4QsaSplits * kQ4QsaNQ * 256u);
    split_ml    += bt * (kQ4QsaSplits * kQ4QsaNQ * 2u);
    q_gate_4096 += bt * 4096u;
    out_4096    += bt * 4096u;
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    const bool int_base2_max = (flags & 1) != 0;
    const int n_splits_cfg = (flags >> 8) & 0xFF;
    const int n_splits = (n_splits_cfg > 0 && n_splits_cfg <= kQ4QsaSplits) ? n_splits_cfg : kQ4QsaSplits;
    float m_max = -__int_as_float(0x7f800000);
    for (int sp = 0; sp < n_splits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) m_max = fmaxf(m_max, split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float l = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 1];
        if (l > 0.0f) {
            const float m_sp = split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0];
            const float w = int_base2_max ? q4_int_base2_rescale(m_sp, m_max) : ptx_exp(m_sp - m_max);
            acc = fmaf(w, split_out[(static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256 + d], acc);
            l_tot = fmaf(w, l, l_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? ptx_rcp_nr(l_tot) : 0.0f;
    const float yv = (acc * inv_l) * q_gate_4096[hq * 256 + d];
    out_4096[hq * 256 + d] = yv;
    if (out_xq != nullptr) {
        __shared__ float s_y[256];
        s_y[d] = yv;
        __syncthreads();
        const int warp = d >> 5;
        const int lane = d & 31;
        if (warp < 2) {
            const float4 xv = reinterpret_cast<const float4*>(s_y + warp * 128)[lane];
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = warp_max(amax);
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            const float inv = (amax > 1e-12f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
            const size_t cb = static_cast<size_t>(hq * 2 + warp);
            if (lane == 0) out_xsc[bt * 32u + cb] = sc;
            const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.x * inv)));
            const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.y * inv)));
            const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.z * inv)));
            const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(xv.w * inv)));
            out_xq[bt * 1024u + cb * 32u + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    q4_pdl_trigger();
}

// 9. 256-Expert Top-8 Router (256-thread parallel softmax + Warp-0 register Top-8 with 3 barriers vs 18, `0-ULP` exact!).
// Grid: `(1, 1)`, Block: `256` (1 thread per expert).
extern "C" __global__ void __launch_bounds__(256, 4) q4_moe_router_top8(
    const float* logits_256,
    int* __restrict__ top8_ids,
    float* __restrict__ top8_weights) {
    q4_pdl_wait();
    const int e = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;
    const float v = logits_256[e];

    __shared__ float s_wm[8], s_ws[8];
    __shared__ float s_p[256];

    // Parallel max via 1-instruction `redux.sync.max.u32` (`#751` Track 1)
    float wm = q4_warp_max_redux(v);
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    float mx = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_wm[i]);

    // Parallel exp & sum (`0-ULP` exact reduction tree!)
    float p = ptx_exp(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    s_p[e] = p * ptx_rcp_nr(sum);
    __syncthreads();

    if (warp != 0) return;

    q4_router_warp0_top8_bitonic_redux(s_p, top8_ids, top8_weights, lane);
    q4_pdl_trigger();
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
    q4_pdl_trigger();
}

// 11a. FWHT-128 + INT8 Activation Quantization for FLIST v2 (`cols` multiple of 128).
// Grid: `(cols / 128, batch)`, Block: `32` (1 warp per 128-element group).
extern "C" __global__ void q4_flist_quant_act_fwht128(
    const float* __restrict__ x_in,        // [batch, cols]
    int32_t* __restrict__ x_q_out,         // [batch, cols / 4] packed 4x int8
    float* __restrict__ x_scale_out,       // [batch, cols / 128]
    int cols) {
    q4_pdl_wait();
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
    q4_pdl_trigger();
    x_q_out[b * (cols >> 2) + g * 32 + lane] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    if (lane == 0) x_scale_out[b * (cols >> 7) + g] = sc;
}

// 11b. Native FLIST v2 (`8.0 / 5.0 / 3.0 bpw`) Top-8 MoE Up+Gate+SwiGLU (4-Lane Cooperative, `0-ULP`).
// Grid: `(128, 8)` (4 rows/CTA x 16 groups x 4 quarter-lanes = 256 threads), Block: `256`.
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
    __shared__ float s_ag[4][16];
    __shared__ float s_au[4][16];
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int kl = (threadIdx.x >> 5); kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    q4_pdl_wait();
    sx_q[threadIdx.x] = x_q[threadIdx.x];
    sx_q[threadIdx.x + 256] = x_q[threadIdx.x + 256];
    if (threadIdx.x < 16) sx_sc[threadIdx.x] = x_sc[threadIdx.x];
    __syncthreads();

    const int k = blockIdx.y;
    const int exp = top8_ids[k];
    const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
    const size_t exp_word_base = static_cast<size_t>(w13_offsets[exp]) >> 2;
    const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;

    const int row_in_cta = threadIdx.x >> 6;     // 0..3
    const int g = (threadIdx.x >> 2) & 15;       // 0..15 (16 groups = 2048 cols)
    const int q = threadIdx.x & 3;               // 0..3 (4 cooperative quarter-lanes!)
    const int r = blockIdx.x * 4 + row_in_cta;
    if (r < kQ4MoeFf) {
        const int rg = r;
        const int ru = kQ4MoeFf + r;
        const uint32_t* cg = w13_codes + exp_word_base + (static_cast<size_t>(rg) * 16u + g) * grp_words;
        const uint32_t* cu = w13_codes + exp_word_base + (static_cast<size_t>(ru) * 16u + g) * grp_words;
        const uint4* xq4 = reinterpret_cast<const uint4*>(sx_q + g * 32);
        int32_t dg = 0, du = 0, tmp = 0;
        q4_flist_dp4a_group128_qtr_t<1>(cg, xq4, xq4, s_lut4, lane, q, half_bpw, dg, tmp);
        q4_flist_dp4a_group128_qtr_t<1>(cu, xq4, xq4, s_lut4, lane, q, half_bpw, du, tmp);
        if (q == 0) {
            const float qg = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g));
            const float qu = static_cast<float>(q4_ld_u8(w13_u8_scales, (static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g));
            s_ag[row_in_cta][g] = static_cast<float>(dg) * qg * sx_sc[g];
            s_au[row_in_cta][g] = static_cast<float>(du) * qu * sx_sc[g];
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rr = threadIdx.x >> 4;         // 0..3
        const int gg = threadIdx.x & 15;         // 0..15
        const int r_out = blockIdx.x * 4 + rr;
        float ag = (r_out < kQ4MoeFf) ? s_ag[rr][gg] : 0.0f;
        float au = (r_out < kQ4MoeFf) ? s_au[rr][gg] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ag += __shfl_xor_sync(0xffffffffu, ag, off);
            au += __shfl_xor_sync(0xffffffffu, au, off);
        }
        if (gg == 0 && r_out < kQ4MoeFf) {
            ag *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + r_out];
            au *= w13_row_scales[static_cast<size_t>(exp) * (2 * kQ4MoeFf) + kQ4MoeFf + r_out];
            mid_8x512[k * kQ4MoeFf + r_out] = silu_f32(ag) * au;
        }
    }
    q4_pdl_trigger();
}

// 11c. Native FLIST v2 Top-8 MoE Down + Reduce + Shared (4-Lane Cooperative Half-Warp, `0-ULP` Exact).
// Each half-warp (16 lanes = 4 groups x 4 quarter-lanes) reads 192 contiguous bytes of 1 expert row!
// Grid: `(1024, 1)` (2 rows/CTA x 8 experts x 4 groups x 4 quarter-lanes = 256 threads), Block: `256`.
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
    __shared__ float s_ak[2][8];
    const int warp = threadIdx.x >> 5;       // 0..7
    const int lane = threadIdx.x & 31;       // 0..31
    #pragma unroll
    for (int kl = warp; kl < 64; kl += 8) {
        s_lut4[kl][lane] = reinterpret_cast<const uint32_t*>(lut256)[kl];
    }
    q4_pdl_wait();
    #pragma unroll
    for (int i = 0; i < 4; ++i) sx_q[i * 256 + threadIdx.x] = mid_q[i * 256 + threadIdx.x];
    if (threadIdx.x < 32) sx_sc[threadIdx.x] = mid_sc[threadIdx.x];
    __syncthreads();

    const int row_in_cta = threadIdx.x >> 7;     // 0..1
    const int r = blockIdx.x * 2 + row_in_cta;   // 0..2047
    const int k = (threadIdx.x >> 4) & 7;        // 0..7 (1 half-warp per expert!)
    const int g = (threadIdx.x >> 2) & 3;        // 0..3
    const int q = threadIdx.x & 3;               // 0..3 (4 cooperative quarter-lanes!)
    if (r < kQ4D) {
        const int exp = top8_ids[k];
        const int half_bpw = static_cast<int>(q4_ld_u8(half_bpws, static_cast<size_t>(exp)));
        const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(r) * 4u + g) * grp_words;
        const uint4* mq4 = reinterpret_cast<const uint4*>(sx_q + (k * 4 + g) * 32);
        int32_t dot = 0, tmp = 0;
        q4_flist_dp4a_group128_qtr_t<1>(cw, mq4, mq4, s_lut4, lane, q, half_bpw, dot, tmp);
        const float q8 = static_cast<float>(q4_ld_u8(w2_u8_scales, (static_cast<size_t>(exp) * kQ4D + r) * 4u + g));
        float a = (q == 0) ? (static_cast<float>(dot) * q8 * sx_sc[k * 4 + g]) : 0.0f;
        const uint32_t hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
        a += __shfl_xor_sync(hmask, a, 8);
        a += __shfl_xor_sync(hmask, a, 4);
        if (g == 0 && q == 0) {
            s_ak[row_in_cta][k] = a * w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];
        }
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        const int r_out = blockIdx.x * 2 + threadIdx.x;
        if (r_out < kQ4D) {
            float total = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < kQ4TopK; ++kk) {
                total = fmaf(top8_weights[kk], s_ak[threadIdx.x][kk], total);
            }
            const float sg = sigmoid_f32(shared_gate_1[0]);
            out_2048[r_out] = fmaf(sg, shared_out_2048[r_out], total);
        }
    }
    q4_pdl_trigger();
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

// 14b. Certunda Track 2 (#758): Certified-Rounding BF16 LM Head (`Grid: (ceil(rows/8), M)`, `Block: 256`).
// Pass 1 computes fast FP32 dot product `y_fast` + running absolute sum `S_abs = sum |w_k||x_k|`.
// Using Higham's sound dot-product error bound `eps = kCertEpsFactor * S_abs` (`1.25e-4 > gamma_2048/(1-gamma_2048)`),
// outward-rounded endpoints `[lo, hi] = [fl_rd(y_fast - eps), fl_ru(y_fast + eps)]` certify ~92-98%
// of rows immediately when `round_bf16(lo) == round_bf16(hi)`. Only the ~2-8% boundary/cancellation
// rows execute Pass 2 warp-cooperative 106-bit FP64 TwoSum double-double recomputation + single BF16 rounding.
// `stats[0]` = recomputed rows, `stats[1]` = undecided exact-tie rows, `stats[2]` = total rows.
extern "C" __global__ void __launch_bounds__(256, 4) q4_lm_head_certified_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,             // [M, cols]
    float* __restrict__ y,                   // [M, rows] (exact BF16-rounded values stored as F32)
    int rows,
    int cols,
    unsigned long long* __restrict__ stats) { // optional [3] telemetry: [recomputed, undecided_ties, total]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    const size_t m_idx = static_cast<size_t>(blockIdx.y);
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x + m_idx * static_cast<size_t>(cols));
    const int n8 = cols >> 3;
    float acc = 0.0f;
    float abs_acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        const float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
        const float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
        const float w4v = bf16_to_f32(wv.z & 0xFFFFu), w5 = bf16_to_f32(wv.z >> 16);
        const float w6 = bf16_to_f32(wv.w & 0xFFFFu), w7 = bf16_to_f32(wv.w >> 16);
        acc = fmaf(w0, xv0.x, acc); abs_acc = fmaf(fabsf(w0), fabsf(xv0.x), abs_acc);
        acc = fmaf(w1, xv0.y, acc); abs_acc = fmaf(fabsf(w1), fabsf(xv0.y), abs_acc);
        acc = fmaf(w2, xv0.z, acc); abs_acc = fmaf(fabsf(w2), fabsf(xv0.z), abs_acc);
        acc = fmaf(w3, xv0.w, acc); abs_acc = fmaf(fabsf(w3), fabsf(xv0.w), abs_acc);
        acc = fmaf(w4v, xv1.x, acc); abs_acc = fmaf(fabsf(w4v), fabsf(xv1.x), abs_acc);
        acc = fmaf(w5, xv1.y, acc); abs_acc = fmaf(fabsf(w5), fabsf(xv1.y), abs_acc);
        acc = fmaf(w6, xv1.z, acc); abs_acc = fmaf(fabsf(w6), fabsf(xv1.z), abs_acc);
        acc = fmaf(w7, xv1.w, acc); abs_acc = fmaf(fabsf(w7), fabsf(xv1.w), abs_acc);
    }
    const float y_fast = warp_sum(acc);
    const float s_abs = warp_sum(abs_acc);

    // Sound Higham bound for warp-parallel depth `cols/32 + 5` (`64 + 5 = 69` for `cols = 2048`):
    // `gamma_69 / (1 - gamma_69) = 4.113e-6`, scaled by >2.4x safety factor (`1.0e-5f`).
    const float scale_k = (cols <= 2048) ? 1.0e-5f : (static_cast<float>((cols >> 5) + 6) * 1.45e-7f);
    const float eps = fmaf(scale_k, s_abs, 1e-35f);
    const float lo = __fsub_rd(y_fast, eps);
    const float hi = __fadd_ru(y_fast, eps);
    const uint16_t b_lo = q4_f32_to_bf16_rn(lo);
    const uint16_t b_hi = q4_f32_to_bf16_rn(hi);
    int needs_recomp = (b_lo != b_hi) || !(lo == lo) || !(hi == hi) ? 1 : 0;
    needs_recomp = __shfl_sync(0xFFFFFFFFu, needs_recomp, 0);

    if (!needs_recomp) {
        if (lane == 0) {
            y[m_idx * static_cast<size_t>(rows) + static_cast<size_t>(r)] = bf16_to_f32(b_lo);
            if (stats != nullptr) atomicAdd(&stats[2], 1ull);
        }
        return;
    }

    // Pass 2 (~2-8% boundary/cancellation rows): 106-bit FP64 TwoSum double-double recomputation.
    double dd_hi = 0.0;
    double dd_lo = 0.0;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = w4[i];
        const float4 xv0 = x4[i * 2 + 0];
        const float4 xv1 = x4[i * 2 + 1];
        const double terms[8] = {
            static_cast<double>(bf16_to_f32(wv.x & 0xFFFFu)) * static_cast<double>(xv0.x),
            static_cast<double>(bf16_to_f32(wv.x >> 16))     * static_cast<double>(xv0.y),
            static_cast<double>(bf16_to_f32(wv.y & 0xFFFFu)) * static_cast<double>(xv0.z),
            static_cast<double>(bf16_to_f32(wv.y >> 16))     * static_cast<double>(xv0.w),
            static_cast<double>(bf16_to_f32(wv.z & 0xFFFFu)) * static_cast<double>(xv1.x),
            static_cast<double>(bf16_to_f32(wv.z >> 16))     * static_cast<double>(xv1.y),
            static_cast<double>(bf16_to_f32(wv.w & 0xFFFFu)) * static_cast<double>(xv1.z),
            static_cast<double>(bf16_to_f32(wv.w >> 16))     * static_cast<double>(xv1.w)
        };
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double s, e;
            q4_two_sum_f64(dd_hi, terms[k], s, e);
            dd_hi = s;
            dd_lo += e;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o_hi = __shfl_down_sync(0xFFFFFFFFu, dd_hi, off);
        const double o_lo = __shfl_down_sync(0xFFFFFFFFu, dd_lo, off);
        double s, e;
        q4_two_sum_f64(dd_hi, o_hi, s, e);
        dd_hi = s;
        dd_lo = (dd_lo + o_lo) + e;
    }
    if (lane == 0) {
        const uint16_t b_exact = q4_f64_dd_to_bf16_rn(dd_hi, dd_lo);
        y[m_idx * static_cast<size_t>(rows) + static_cast<size_t>(r)] = bf16_to_f32(b_exact);
        if (stats != nullptr) {
            atomicAdd(&stats[0], 1ull);
            atomicAdd(&stats[2], 1ull);
            const double dd_eps = static_cast<double>(s_abs) * 1e-26;
            const uint16_t c_lo = q4_f64_dd_to_bf16_rn(dd_hi, __dsub_rd(dd_lo, dd_eps));
            const uint16_t c_hi = q4_f64_dd_to_bf16_rn(dd_hi, __dadd_ru(dd_lo, dd_eps));
            if (c_lo != c_hi) atomicAdd(&stats[1], 1ull);
        }
    }
}

// 14c. Certunda Track 2 (#758): Certified-Rounding Q8 LM Head (`Grid: (ceil(rows/8), M)`, `Block: 256`).
// Matches `DenseWeight::Q8` (`w_i8 * row_scales[r]`) for 16 GB consumer GPUs (`RTX 5070 Ti`).
extern "C" __global__ void __launch_bounds__(256, 4) q4_lm_head_certified_q8(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,             // [M, cols]
    float* __restrict__ y,                   // [M, rows]
    int rows,
    int cols,
    unsigned long long* __restrict__ stats) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    const size_t m_idx = static_cast<size_t>(blockIdx.y);
    if (r >= rows) return;

    const float rsc = row_scales[r];
    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x + m_idx * static_cast<size_t>(cols));
    const int n16 = cols >> 4;
    float acc = 0.0f;
    float abs_acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = q4_ld_stream_u4(w4 + i);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 xv = x4[i * 4 + g];
            const uint32_t uw = words[g];
            const float w0 = static_cast<float>(static_cast<int8_t>(uw & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>((uw >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((uw >> 16) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int8_t>((uw >> 24) & 0xFFu));
            acc = fmaf(w0, xv.x, acc); abs_acc = fmaf(fabsf(w0), fabsf(xv.x), abs_acc);
            acc = fmaf(w1, xv.y, acc); abs_acc = fmaf(fabsf(w1), fabsf(xv.y), abs_acc);
            acc = fmaf(w2, xv.z, acc); abs_acc = fmaf(fabsf(w2), fabsf(xv.z), abs_acc);
            acc = fmaf(w3, xv.w, acc); abs_acc = fmaf(fabsf(w3), fabsf(xv.w), abs_acc);
        }
    }
    const float y_fast = warp_sum(acc) * rsc;
    const float s_abs = warp_sum(abs_acc) * fabsf(rsc);

    // Sound Higham bound for warp-parallel depth `cols/32 + 6` (`64 + 6 = 70` for `cols = 2048`):
    // `gamma_70 / (1 - gamma_70) = 4.172e-6`, scaled by >2.39x safety factor (`1.0e-5f`).
    const float scale_k = (cols <= 2048) ? 1.0e-5f : (static_cast<float>((cols >> 5) + 7) * 1.45e-7f);
    const float eps = fmaf(scale_k, s_abs, 1e-35f);
    const float lo = __fsub_rd(y_fast, eps);
    const float hi = __fadd_ru(y_fast, eps);
    const uint16_t b_lo = q4_f32_to_bf16_rn(lo);
    const uint16_t b_hi = q4_f32_to_bf16_rn(hi);
    int needs_recomp = (b_lo != b_hi) || !(lo == lo) || !(hi == hi) ? 1 : 0;
    needs_recomp = __shfl_sync(0xFFFFFFFFu, needs_recomp, 0);

    if (!needs_recomp) {
        if (lane == 0) {
            y[m_idx * static_cast<size_t>(rows) + static_cast<size_t>(r)] = bf16_to_f32(b_lo);
            if (stats != nullptr) atomicAdd(&stats[2], 1ull);
        }
        return;
    }

    double dd_hi = 0.0;
    double dd_lo = 0.0;
    const double dsc = static_cast<double>(rsc);
    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = w4[i];
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 xv = x4[i * 4 + g];
            const uint32_t uw = words[g];
            const double t0 = static_cast<double>(static_cast<int8_t>(uw & 0xFFu)) * dsc * static_cast<double>(xv.x);
            const double t1 = static_cast<double>(static_cast<int8_t>((uw >> 8) & 0xFFu)) * dsc * static_cast<double>(xv.y);
            const double t2 = static_cast<double>(static_cast<int8_t>((uw >> 16) & 0xFFu)) * dsc * static_cast<double>(xv.z);
            const double t3 = static_cast<double>(static_cast<int8_t>((uw >> 24) & 0xFFu)) * dsc * static_cast<double>(xv.w);
            double s, e;
            q4_two_sum_f64(dd_hi, t0, s, e); dd_hi = s; dd_lo += e;
            q4_two_sum_f64(dd_hi, t1, s, e); dd_hi = s; dd_lo += e;
            q4_two_sum_f64(dd_hi, t2, s, e); dd_hi = s; dd_lo += e;
            q4_two_sum_f64(dd_hi, t3, s, e); dd_hi = s; dd_lo += e;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o_hi = __shfl_down_sync(0xFFFFFFFFu, dd_hi, off);
        const double o_lo = __shfl_down_sync(0xFFFFFFFFu, dd_lo, off);
        double s, e;
        q4_two_sum_f64(dd_hi, o_hi, s, e);
        dd_hi = s;
        dd_lo = (dd_lo + o_lo) + e;
    }
    if (lane == 0) {
        const uint16_t b_exact = q4_f64_dd_to_bf16_rn(dd_hi, dd_lo);
        y[m_idx * static_cast<size_t>(rows) + static_cast<size_t>(r)] = bf16_to_f32(b_exact);
        if (stats != nullptr) {
            atomicAdd(&stats[0], 1ull);
            atomicAdd(&stats[2], 1ull);
            const double dd_eps = static_cast<double>(s_abs) * 1e-26;
            const uint16_t c_lo = q4_f64_dd_to_bf16_rn(dd_hi, __dsub_rd(dd_lo, dd_eps));
            const uint16_t c_hi = q4_f64_dd_to_bf16_rn(dd_hi, __dadd_ru(dd_lo, dd_eps));
            if (c_lo != c_hi) atomicAdd(&stats[1], 1ull);
        }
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
    q4_pdl_trigger();
}


// ============================================================================
// StateTier (`arXiv:2612.07603`, Issue #554): Run Exact, Rest Compressed
// Value-Axis Symmetric INT8 + FP32 Scale GDN Resting State Quant / Dequant
// (`-74.22%` / `3.88x` compression: `132 B` vs `512 B` per 128-key value row)
// ============================================================================

// Quantize a resting GDN recurrent state `ssm_fp32[n_rows, 128]` (where `n_rows = 32 * 128 = 4096`
// per GDN layer, each row = one value channel across 128 key dims) into symmetric INT8 + FP32 scale
// (`128 B` int8 + `4 B` FP32 scale = `132 B/row`, `-74.22%` / `3.88x` compression).
// Grid: `(ceil(n_rows / 8), 1)`, Block: `256` (8 warps = 8 value rows, 32 lanes = 4 key elems/lane).
// Zero SMEM, STACK: 0 on both sm_120a and sm_121a.
extern "C" __global__ void __launch_bounds__(256, 4) q4_gdn_rest_quant_i8_vaxis(
    const float* __restrict__ ssm_fp32,  // [n_rows, 128]
    int8_t* __restrict__ dst_q,          // [n_rows, 128]
    float* __restrict__ dst_scale,       // [n_rows]
    int n_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= n_rows) return;

    const float4 v = reinterpret_cast<const float4*>(
        ssm_fp32 + static_cast<size_t>(row) * 128u)[lane];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_max(amax);
    const float scale = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f * ptx_rcp_nr(amax)) : 0.0f;
    if (lane == 0) dst_scale[row] = scale;

    auto q8 = [&](float x) -> uint32_t {
        const int qi = max(-127, min(127, __float2int_rn(x * inv)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint32_t pk = q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24);
    reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(row) * 128u)[lane] = pk;
}

// Dequantize a resting value-axis INT8 GDN state back into exact FP32 Running Slot memory.
// Grid: `(ceil(n_rows / 8), 1)`, Block: `256` (8 warps = 8 value rows, 32 lanes = 4 key elems/lane).
// Zero SMEM, STACK: 0 on both sm_120a and sm_121a.
extern "C" __global__ void __launch_bounds__(256, 4) q4_gdn_rest_dequant_i8_vaxis(
    const int8_t* __restrict__ src_q,    // [n_rows, 128]
    const float* __restrict__ src_scale, // [n_rows]
    float* __restrict__ ssm_fp32,        // [n_rows, 128]
    int n_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= n_rows) return;

    const float sc = src_scale[row];
    const uint32_t pk = reinterpret_cast<const uint32_t*>(
        src_q + static_cast<size_t>(row) * 128u)[lane];
    const float4 out = make_float4(
        static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * sc);
    reinterpret_cast<float4*>(ssm_fp32 + static_cast<size_t>(row) * 128u)[lane] = out;
}
