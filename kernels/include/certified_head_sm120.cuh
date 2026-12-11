// LeanSonic — Clean-Room Certified Proxy Greedy LM Head (`Issue #315`)
// ============================================================================
// 4-Stage `NVFP4` (`mxf4nvf4` Tensor Core) + Outward-Rounded Cauchy-Schwarz
// Certified Greedy LM Head for `Inkling-2-Mini` (`Planar Q8_64`, `softcap = 30`)
// and `Qwen3.8-Flash-Next` (`Q4_32` & `Q8_32`, direct logit cutoff).
//
// Attribution: Inspired by the mathematical `CERT_HEAD` concept in Frankengine
// (`Alexintosh/Frankengine`, Apache-2.0 License). All PTX, layouts, outward
// interval bounds, and CUDA kernels in this file are clean-room originals
// formally verified in `spec/LeanSonic/Proofs/CertifiedHead.lean`. See `CREDITS.md`.
//
// Gate 2 Invariants (`ci/audit_sass.py`):
//   - `STACK: 0` (zero local-memory spills)
//   - Zero `CALL.REL.NOINC` (inline PTX `.rp`/`.rm`/`.approx` only; `sqrt_up`
//     certified via `mul.rm.f32(y, y) >= s`)
//   - Zero scalar 8-bit `LDG.E.[U/S]8` (all global reads use 32/64/128-bit words)

#pragma once

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) || (__CUDA_ARCH__ == 1210 && (defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))))
#define CERT_HEAD_HAS_SM120_BLOCKSCALE 1
#else
#define CERT_HEAD_HAS_SM120_BLOCKSCALE 0
#endif

namespace leansonic::cert_head {

#ifdef __CUDACC_RTC__
static constexpr uint32_t kMaxSuspects = 16384u;
#else
static constexpr uint32_t kMaxSuspects = leansonic::verified::kCertHeadMaxSuspectRows;
static_assert(kMaxSuspects == 16384u, "CERT_HEAD_MAX_SUSPECT_ROWS mismatch with Lean 4 spec");
#endif

// Weight / activation mode selector:
//   0 = Inkling-2 Planar Q8_64 (`w`: `[V, cols/16] uint4`, `w_sc`: `[V, cols/64] float`,
//       `x`: `[M, cols/16] uint4`, `x_sc`: `[M, cols/64] float`)
//   1 = Qwen3.8 Group-32 Q4 (`w`: `[V, cols/32] uint4`, `w_sc`: `[V, cols/64] uint32_t` BF16x2,
//       `w_bi`: `[V, cols/64] uint32_t` BF16x2, `x`: `[M, cols/4] float4`)
//   2 = Qwen3.8 Group-32 Symmetric Q8 (`w`: `[V, cols/4] uint32_t`,
//       `w_sc`: `[V, cols/64] uint32_t` BF16x2, `x`: `[M, cols/4] float4`)

// ----------------------------------------------------------------------------
// 1. Inline PTX Directed Rounding (`+inf` / `-inf`) & `.approx` Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ float ch_add_ru(float a, float b) {
    float r;
    asm("add.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ch_sub_ru(float a, float b) {
    float r;
    asm("sub.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ch_sub_rd(float a, float b) {
    float r;
    asm("sub.rm.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ch_mul_ru(float a, float b) {
    float r;
    asm("mul.rp.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ch_mul_rd(float a, float b) {
    float r;
    asm("mul.rm.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ch_fma_ru(float a, float b, float c) {
    float r;
    asm("fma.rp.f32 %0, %1, %2, %3;\n" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float ch_fma_rd(float a, float b, float c) {
    float r;
    asm("fma.rm.f32 %0, %1, %2, %3;\n" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float ch_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ch_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ch_pos_inf() {
    return __uint_as_float(0x7F800000u);
}

__device__ __forceinline__ float ch_neg_inf() {
    return __uint_as_float(0xFF800000u);
}

// `CALL`-free certified upper square root (`certified_sqrt_upper_via_mul_rd` in Lean 4):
// Returns `y` proven to satisfy `y * y >= ch_mul_rd(y, y) >= s` (or `+inf` on overflow/NaN).
__device__ __forceinline__ float ch_sqrt_up_certified(float s) {
    if (!(s >= 0.0f)) return ch_pos_inf();
    if (s == 0.0f) return 0.0f;
    if (!(s < 3.402823e38f)) return ch_pos_inf();
    const float s_eff = (s < 1.0e-36f) ? 1.0e-36f : s;
    float y;
    asm("sqrt.approx.f32 %0, %1;\n" : "=f"(y) : "f"(s_eff));
    if (!(y > 0.0f)) y = 1.0e-18f;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        if (ch_mul_rd(y, y) >= s_eff) return y;
        uint32_t u = __float_as_uint(y);
        if (u >= 0x7F7FFFFFu) return ch_pos_inf();
        y = __uint_as_float(u + 1u);
    }
    return (ch_mul_rd(y, y) >= s_eff) ? y : ch_pos_inf();
}

__device__ __forceinline__ float ch_warp_sum_rn(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float ch_warp_sum_ru(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = ch_add_ru(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float ch_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

// Order-isomorphic IEEE-754 float <-> `uint32_t` encoding (`-0.0f` normalized to `+0.0f`).
__device__ __forceinline__ uint32_t ch_float_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ch_ord_u32_to_float(uint32_t ord) {
    uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (~ord);
    return __uint_as_float(u);
}

// Packs `(score, vocab_id)` so unsigned `uint64_t` `>` matches `lexBeats`
// (`score_a > score_b || (score_a == score_b && id_a < id_b)`) bit-for-bit (`0-ULP`).
// `NaN` maps to `0ULL` so it never beats any valid row.
__device__ __forceinline__ uint64_t ch_pack_lex_key(float score, int32_t id) {
    if (!(score == score)) return 0ULL;
    const uint64_t hi = static_cast<uint64_t>(ch_float_to_ord_u32(score));
    const uint64_t lo = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
    return (hi << 32) | lo;
}

__device__ __forceinline__ int32_t ch_unpack_lex_id(uint64_t key) {
    if (key == 0ULL) return 0;
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ uint64_t ch_shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

template <typename T>
__device__ __forceinline__ const T* ch_pdl_in(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

template <typename T>
__device__ __forceinline__ T* ch_pdl_in_mut(T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

// ----------------------------------------------------------------------------
// 2. `NVFP4` (`E2M1` + `UE4M3`) & `mxf4nvf4.m16n8k64` Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ float ch_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ch_load_bf16_u32(const uint32_t* p_u32, size_t idx) {
    const uint32_t pair = p_u32[idx >> 1];
    const uint16_t u = ((idx & 1u) == 0u)
        ? static_cast<uint16_t>(pair & 0xFFFFu)
        : static_cast<uint16_t>(pair >> 16);
    return ch_bf16_to_f32(u);
}

__device__ __forceinline__ float ch_ue4m3_to_f32(uint32_t b) {
    b &= 0x7Fu;
    if (b == 0u || b == 0x7Fu) return 0.0f;
    if (b < 8u) return static_cast<float>(b) * (1.0f / 512.0f);
    return __uint_as_float((b + (120u << 3)) << 20);
}

__device__ __forceinline__ uint8_t ch_f32_to_ue4m3_clamped(float x) {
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
        // Subnormal UE4M3: step = 2^-9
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
    const uint32_t raw = (e4 << 3) | m3;
    return static_cast<uint8_t>(raw > 0x7Eu ? 0x7Eu : raw);
#endif
}

__device__ __forceinline__ float ch_e2m1_to_f32(uint32_t c) {
    const uint32_t m = c & 7u;
    const float mag = (m < 2u)
        ? (0.5f * static_cast<float>(m))
        : (((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u)));
    return (c & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t ch_f32_to_e2m1_sw(float v) {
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

__device__ __forceinline__ uint2 ch_pack_e2m1_sub16(const float (&x)[16], float inv) {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
#if CERT_HEAD_HAS_SM120_BLOCKSCALE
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
        const uint32_t b0 = ch_f32_to_e2m1_sw(x[j] * inv) | (ch_f32_to_e2m1_sw(x[j + 8] * inv) << 4);
        const uint32_t b1 = ch_f32_to_e2m1_sw(x[j + 4] * inv) | (ch_f32_to_e2m1_sw(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

__device__ __forceinline__ float ch_unpack_e2m1_elem(uint2 pk, int idx) {
    const int j = idx & 3;
    const uint32_t word = (idx & 4) ? pk.y : pk.x;
    const uint32_t byte_v = (word >> (8 * j)) & 0xFFu;
    const uint32_t code = (idx & 8) ? (byte_v >> 4) : (byte_v & 0xFu);
    return ch_e2m1_to_f32(code);
}

// Pre-swizzled `mxf4nvf4.m16n8k64` step with exact warp-shuffle software fallback for non-`sm_120a` JIT.
__device__ __forceinline__ void ch_mma_nvfp4_m16n8k64(
    float (&c)[4],
    uint4 wa,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb,
    const uint32_t* sm_x_stage_u32, // [16][16] (`sm_x_codes[st][tok][u * 8 + word]`)
    const uint2* sm_x_sc_stage,     // [16]
    int nt,
    int u,
    int lane) {
#if CERT_HEAD_HAS_SM120_BLOCKSCALE
    (void)sm_x_stage_u32; (void)sm_x_sc_stage; (void)nt; (void)u; (void)lane;
    constexpr unsigned short kId = 0;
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
            const float ws = ch_ue4m3_to_f32((ws4 >> (8 * sb)) & 0x7Fu);
            const float xs = ch_ue4m3_to_f32((xs4 >> (8 * sb)) & 0x7Fu);
            const uint2 wpk = make_uint2(wr[2 * sb], wr[2 * sb + 1]);
            const uint2 xpk = make_uint2(xr[2 * sb], xr[2 * sb + 1]);
            float sub_s = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                sub_s += ch_unpack_e2m1_elem(wpk, e) * ch_unpack_e2m1_elem(xpk, e);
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

// ----------------------------------------------------------------------------
// 3. Exact `0-ULP` Target Row Evaluators (`Mode 0`: Ink2 Q8, `Mode 1`: Q38 Q4, `Mode 2`: Q38 Q8)
// ----------------------------------------------------------------------------

template <unsigned Select>
__device__ __forceinline__ uint32_t ch_q38_scaled_q8_pair(uint32_t word, uint32_t scales) {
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

__device__ __forceinline__ float4 ch_q38_scaled_q8_word(uint32_t word, uint16_t scale) {
    const uint32_t scales = static_cast<uint32_t>(scale) * 0x10001u;
    const uint32_t lo = ch_q38_scaled_q8_pair<0x4140>(word, scales);
    const uint32_t hi = ch_q38_scaled_q8_pair<0x4342>(word, scales);
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

union ChExactActSmem {
    struct {
        uint4 xq[160];
        float xsc[40];
    } q8_64;
    float4 x9[80 * 9];
    float4 x4[640];
};

__device__ __forceinline__ void ch_stage_exact_act(
    int32_t mode,
    const void* x_ptr,
    const void* x_sc_ptr,
    int32_t m,
    int32_t cols,
    ChExactActSmem& smem,
    int tid) {
    if (mode == 0) {
        const int cols16 = cols >> 4;
        const int cols64 = cols >> 6;
        const uint4* xq = static_cast<const uint4*>(x_ptr) + static_cast<size_t>(m) * cols16;
        const float* xs = static_cast<const float*>(x_sc_ptr) + static_cast<size_t>(m) * cols64;
        if (tid < cols16) smem.q8_64.xq[tid] = xq[tid];
        if (tid < cols64) smem.q8_64.xsc[tid] = xs[tid];
    } else if (mode == 1) {
        const int n_groups = cols >> 5;
        const float4* x4 = static_cast<const float4*>(x_ptr) + static_cast<size_t>(m) * (cols >> 2);
        const int sub = tid & 7;
        const int groups_per_step = 32; // 256 >> 3
        const int n_steps = (n_groups + groups_per_step - 1) >> 5;
        for (int step = 0; step < n_steps; ++step) {
            const int g = step * 32 + (tid >> 3);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g < n_groups) {
                v = x4[g * 8 + sub];
                smem.x9[g * 9 + sub] = v;
            }
            float s = (v.x + v.y) + (v.z + v.w);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (g < n_groups && sub == 0) {
                smem.x9[g * 9 + 8] = make_float4(s, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        const int words = cols >> 2;
        const float4* x4 = static_cast<const float4*>(x_ptr) + static_cast<size_t>(m) * words;
        for (int i = tid; i < words; i += 256) {
            smem.x4[i] = x4[i];
        }
    }
}

__device__ __forceinline__ float ch_apply_softcap(float raw_dot, float softcap) {
    if (softcap > 0.0f) {
        return __fmul_rn(softcap, ch_tanh(__fmul_rn(raw_dot, ch_rcp(softcap))));
    }
    return raw_dot;
}

// Evaluates exact row `v` across all 32 lanes of a warp with `0-ULP` identical reduction order
// to `ink2_q8_dp4a_gemv_c2304`, `q38_q4_gemv_2560_r2`, and `q38_dense_q8_gemv`.
__device__ __forceinline__ float ch_eval_exact_row_warp(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    int32_t v,
    int32_t cols,
    float softcap,
    const ChExactActSmem& smem,
    int lane) {
    float acc = 0.0f;
    if (mode == 0) {
        const int cols16 = cols >> 4;
        const int cols64 = cols >> 6;
        const uint4* wr = static_cast<const uint4*>(w_ptr) + static_cast<size_t>(v) * cols16;
        const float* sr = static_cast<const float*>(w_sc_ptr) + static_cast<size_t>(v) * cols64;
        for (int c16 = lane; c16 < cols16; c16 += 32) {
            const uint4 wq = wr[c16];
            const uint4 xq = smem.q8_64.xq[c16];
            const float ws = sr[c16 >> 2];
            const float xs = smem.q8_64.xsc[c16 >> 2];
            int d0 = __dp4a(static_cast<int>(wq.x), static_cast<int>(xq.x), 0);
            d0 = __dp4a(static_cast<int>(wq.y), static_cast<int>(xq.y), d0);
            d0 = __dp4a(static_cast<int>(wq.z), static_cast<int>(xq.z), d0);
            d0 = __dp4a(static_cast<int>(wq.w), static_cast<int>(xq.w), d0);
            acc = __fmaf_rn(static_cast<float>(d0), __fmul_rn(ws, xs), acc);
        }
    } else if (mode == 1) {
        const int n_groups = cols >> 5;
        const int sc_stride = cols >> 6;
        const uint4* wr = static_cast<const uint4*>(w_ptr) + static_cast<size_t>(v) * n_groups;
        const uint32_t* scr = static_cast<const uint32_t*>(w_sc_ptr) + static_cast<size_t>(v) * sc_stride;
        const uint32_t* bir = static_cast<const uint32_t*>(w_bi_ptr) + static_cast<size_t>(v) * sc_stride;
        for (int g = lane; g < n_groups; g += 32) {
            const uint4 pk = wr[g];
            const float sc = ch_load_bf16_u32(scr, g);
            const float bi = ch_load_bf16_u32(bir, g);
            const float4* grp9 = smem.x9 + g * 9;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int w_idx = 0; w_idx < 4; ++w_idx) {
                const uint32_t w = (w_idx == 0) ? pk.x : ((w_idx == 1) ? pk.y : ((w_idx == 2) ? pk.z : pk.w));
                const float4 x0 = grp9[w_idx * 2];
                const float4 x1 = grp9[w_idx * 2 + 1];
                a0 = __fmaf_rn(static_cast<float>(w & 0xFu), x0.x, a0);
                a1 = __fmaf_rn(static_cast<float>((w >> 4) & 0xFu), x0.y, a1);
                a2 = __fmaf_rn(static_cast<float>((w >> 8) & 0xFu), x0.z, a2);
                a3 = __fmaf_rn(static_cast<float>((w >> 12) & 0xFu), x0.w, a3);
                a0 = __fmaf_rn(static_cast<float>((w >> 16) & 0xFu), x1.x, a0);
                a1 = __fmaf_rn(static_cast<float>((w >> 20) & 0xFu), x1.y, a1);
                a2 = __fmaf_rn(static_cast<float>((w >> 24) & 0xFu), x1.z, a2);
                a3 = __fmaf_rn(static_cast<float>((w >> 28) & 0xFu), x1.w, a3);
            }
            const float dot_nx = (a0 + a1) + (a2 + a3);
            acc += __fmaf_rn(dot_nx, sc, bi * grp9[8].x);
        }
    } else {
        const int words = cols >> 2;
        const int sc_u32_stride = cols >> 6;
        const uint32_t* wr = static_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(v) * words;
        const uint32_t* scr_u32 = static_cast<const uint32_t*>(w_sc_ptr) + static_cast<size_t>(v) * sc_u32_stride;
        for (int i = lane; i < words; i += 32) {
            const int g = i >> 3;
            const uint32_t sp = scr_u32[g >> 1];
            const uint16_t scale = ((g & 1) == 0)
                ? static_cast<uint16_t>(sp & 0xFFFFu)
                : static_cast<uint16_t>(sp >> 16);
            const float4 q = ch_q38_scaled_q8_word(wr[i], scale);
            const float4 xv = smem.x4[i];
            acc = __fmaf_rn(q.x, xv.x, acc);
            acc = __fmaf_rn(q.y, xv.y, acc);
            acc = __fmaf_rn(q.z, xv.z, acc);
            acc = __fmaf_rn(q.w, xv.w, acc);
        }
    }
    const float raw_dot = ch_warp_sum_rn(acc);
    return ch_apply_softcap(raw_dot, softcap);
}

// Decodes 16 exact weight intervals `[w_lo, w_hi]` + rounding magnitude `r_mag` for sub-block `b16` of row `v`.
__device__ __forceinline__ void ch_load_weight_sub16(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const float* chan_scale,
    int32_t v,
    int32_t cols,
    int32_t b16,
    float (&w_mid)[16],
    float (&w_lo)[16],
    float (&w_hi)[16],
    float (&r_mag)[16]) {
    const float* cs = chan_scale + b16 * 16;
    if (mode == 0) {
        const int cols16 = cols >> 4;
        const int cols64 = cols >> 6;
        const uint4 wq = static_cast<const uint4*>(w_ptr)[static_cast<size_t>(v) * cols16 + b16];
        const float sc = static_cast<const float*>(w_sc_ptr)[static_cast<size_t>(v) * cols64 + (b16 >> 2)];
        const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int j = w * 4 + b;
                const float q = static_cast<float>(static_cast<int8_t>((words[w] >> (8 * b)) & 0xFFu));
                const float d = cs[j];
                const float lo = ch_mul_rd(q, sc) * d;
                const float hi = ch_mul_ru(q, sc) * d;
                w_lo[j] = (lo < hi) ? lo : hi;
                w_hi[j] = (lo < hi) ? hi : lo;
                w_mid[j] = __fmul_rn(q, sc) * d;
                r_mag[j] = fabsf(w_hi[j]);
                if (fabsf(w_lo[j]) > r_mag[j]) r_mag[j] = fabsf(w_lo[j]);
            }
        }
    } else if (mode == 1) {
        const int n_groups = cols >> 5;
        const int sc_stride = cols >> 6;
        const int g = b16 >> 1;
        const int half = b16 & 1;
        const uint4 pk = static_cast<const uint4*>(w_ptr)[static_cast<size_t>(v) * n_groups + g];
        const float sc = ch_load_bf16_u32(static_cast<const uint32_t*>(w_sc_ptr) + static_cast<size_t>(v) * sc_stride, g);
        const float bi = ch_load_bf16_u32(static_cast<const uint32_t*>(w_bi_ptr) + static_cast<size_t>(v) * sc_stride, g);
        const uint32_t w_lo32 = (half == 0) ? pk.x : pk.z;
        const uint32_t w_hi32 = (half == 0) ? pk.y : pk.w;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float n0 = static_cast<float>((w_lo32 >> (4 * k)) & 0xFu);
            const float n1 = static_cast<float>((w_hi32 >> (4 * k)) & 0xFu);
            const float d0 = cs[k];
            const float d1 = cs[8 + k];
            w_lo[k]     = ch_fma_rd(n0, sc, bi) * d0;
            w_hi[k]     = ch_fma_ru(n0, sc, bi) * d0;
            w_mid[k]    = __fmaf_rn(n0, sc, bi) * d0;
            r_mag[k]    = ch_add_ru(fabsf(n0 * sc), fabsf(bi)) * d0;
            w_lo[8 + k]  = ch_fma_rd(n1, sc, bi) * d1;
            w_hi[8 + k]  = ch_fma_ru(n1, sc, bi) * d1;
            w_mid[8 + k] = __fmaf_rn(n1, sc, bi) * d1;
            r_mag[8 + k] = ch_add_ru(fabsf(n1 * sc), fabsf(bi)) * d1;
        }
    } else {
        const int words = cols >> 2;
        const int sc_u32_stride = cols >> 6;
        const int g = b16 >> 1;
        const uint32_t sp = static_cast<const uint32_t*>(w_sc_ptr)[static_cast<size_t>(v) * sc_u32_stride + (g >> 1)];
        const uint16_t scale = ((g & 1) == 0)
            ? static_cast<uint16_t>(sp & 0xFFFFu)
            : static_cast<uint16_t>(sp >> 16);
        const uint32_t* wr = static_cast<const uint32_t*>(w_ptr) + static_cast<size_t>(v) * words + b16 * 4;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 q = ch_q38_scaled_q8_word(wr[w], scale);
            const float vals[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int j = w * 4 + b;
                const float vw = vals[b] * cs[j];
                w_lo[j] = vw;
                w_hi[j] = vw;
                w_mid[j] = vw;
                r_mag[j] = fabsf(vw);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Kernel 1: Load-Time GPU Calibration (`cert_head_calibrate_nvfp4_impl`)
//    Grid: `((vocab + 15) / 16, 1)`, Block: `256` (`8` warps = `16` rows/CTA)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_calibrate_nvfp4_impl(
    int32_t mode,
    const void* w_ptr,
    const void* w_sc_ptr,
    const void* w_bi_ptr,
    const float* chan_scale,        // [cols] exact powers of 2 `2^{e_j}`
    uint4* out_proxy_w_u128,        // [v_tiles16, cols/64, 32] pre-swizzled operand A
    uint32_t* out_proxy_sc_u32,     // [v_tiles16, cols/64, 16] packed `UE4M3x4`
    float* out_row_scale,           // [vocab]
    float2* out_bounds,             // [vocab] `(B_v, P_v)` outward-rounded
    int32_t vocab,
    int32_t cols,
    int32_t fault_mode) {
    __shared__ uint2 sm_raw[16][32];   // 4,096 B
    __shared__ uint32_t sm_sc[16][8];  //   512 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile16 = blockIdx.x;
    const int nb16 = cols >> 4;
    const int n64 = cols >> 6;

    if (fault_mode == 1 && tile16 == 0) {
        if (tid == 0) out_row_scale[vocab + 16384] = 1.0f;
        return;
    }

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
        if (v < vocab) {
            float amax = 0.0f;
            for (int b16 = lane; b16 < nb16; b16 += 32) {
                float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
                ch_load_weight_sub16(mode, w_ptr, w_sc_ptr, w_bi_ptr, chan_scale, v, cols, b16,
                                     w_mid, w_lo, w_hi, r_mag);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    amax = fmaxf(amax, fabsf(w_mid[j]));
                }
            }
            amax = ch_warp_max(amax);
            if (!(amax < 3.4e38f)) {
                bad_row[sub_r] = true;
            } else {
                const float g = amax * (1.0f / 2688.0f);
                row_sc_pair[sub_r] = g;
                inv_g_pair[sub_r] = (g > 0.0f) ? ch_rcp(g) : 0.0f;
            }
            if (lane == 0) {
                out_row_scale[v] = row_sc_pair[sub_r];
            }
        }
    }

    for (int ks_base = 0; ks_base < n64; ks_base += 8) {
        const int chunk64 = ((n64 - ks_base) < 8) ? (n64 - ks_base) : 8;
        const int chunk16 = chunk64 * 4;

        #pragma unroll
        for (int sub_r = 0; sub_r < 2; ++sub_r) {
            const int r = warp_id * 2 + sub_r;
            const int v = tile16 * 16 + r;
            uint2 best_pk = make_uint2(0u, 0u);
            uint32_t best_sb = 0u;

            if (v < vocab && !bad_row[sub_r] && lane < chunk16) {
                const int b16 = ks_base * 4 + lane;
                float w_mid[16], w_lo[16], w_hi[16], r_mag[16];
                ch_load_weight_sub16(mode, w_ptr, w_sc_ptr, w_bi_ptr, chan_scale, v, cols, b16,
                                     w_mid, w_lo, w_hi, r_mag);
                float bm = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    bm = fmaxf(bm, fabsf(w_mid[j]));
                    r_sq[sub_r] = ch_fma_ru(r_mag[j], r_mag[j], r_sq[sub_r]);
                }

                const float g_row = row_sc_pair[sub_r];
                const uint8_t sb_center = ch_f32_to_ue4m3_clamped(bm * inv_g_pair[sub_r] * (1.0f / 6.0f));
                float best_mse = ch_pos_inf();

                // 5-candidate L2-optimal `UE4M3` block scale search around `sb_center`:
                #pragma unroll
                for (int delta = -2; delta <= 2; ++delta) {
                    int cand_i = static_cast<int>(sb_center) + delta;
                    if (cand_i < 0) cand_i = 0;
                    if (cand_i > 0x7E) cand_i = 0x7E;
                    const uint32_t cand_sb = static_cast<uint32_t>(cand_i);
                    const float sd = ch_ue4m3_to_f32(cand_sb) * g_row;
                    const float inv_sd = (sd > 0.0f) ? ch_rcp(sd) : 0.0f;
                    const uint2 pk = ch_pack_e2m1_sub16(w_mid, inv_sd);
                    float mse = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float diff = w_mid[j] - ch_unpack_e2m1_elem(pk, j) * sd;
                        mse = __fmaf_rn(diff, diff, mse);
                    }
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_pk = pk;
                        best_sb = cand_sb;
                    }
                }

                // Certified outward interval accumulation of `||w' - \hat{w}'||_2^2` and `||\hat{w}'||_2^2`:
                const float ws_exact = ch_ue4m3_to_f32(best_sb);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float prod_exact = ch_unpack_e2m1_elem(best_pk, j) * ws_exact; // exact 8-bit mantissa!
                    const float wh_a = ch_mul_rd(prod_exact, g_row);
                    const float wh_b = ch_mul_ru(prod_exact, g_row);
                    const float wh_lo = (wh_a < wh_b) ? wh_a : wh_b;
                    const float wh_hi = (wh_a < wh_b) ? wh_b : wh_a;
                    const float wh_mag = fmaxf(fabsf(wh_lo), fabsf(wh_hi));
                    proxy_sq[sub_r] = ch_fma_ru(wh_mag, wh_mag, proxy_sq[sub_r]);

                    const float d_lo = ch_sub_rd(w_lo[j], wh_hi);
                    const float d_hi = ch_sub_ru(w_hi[j], wh_lo);
                    const float abs_d = fmaxf(fabsf(d_lo), fabsf(d_hi));
                    err_sq[sub_r] = ch_fma_ru(abs_d, abs_d, err_sq[sub_r]);
                }
            }

            if (lane < chunk16) {
                sm_raw[r][lane] = best_pk;
            }
            uint32_t packed_sc = best_sb | (__shfl_xor_sync(0xFFFFFFFFu, best_sb, 1) << 8);
            packed_sc |= __shfl_xor_sync(0xFFFFFFFFu, packed_sc, 2) << 16;
            if (lane < chunk16 && (lane & 3) == 0) {
                sm_sc[r][lane >> 2] = packed_sc;
            }
        }
        __syncthreads();

        if (warp_id < chunk64) {
            const int ks64 = ks_base + warp_id;
            const int g = lane >> 2;
            const int t = lane & 3;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_raw[g][warp_id * 4]);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sm_raw[g + 8][warp_id * 4]);
            const size_t base_idx = (static_cast<size_t>(tile16) * n64 + ks64);
            out_proxy_w_u128[base_idx * 32u + lane] = make_uint4(p0[t], p1[t], p0[4 + t], p1[4 + t]);
            if (lane < 16) {
                out_proxy_sc_u32[base_idx * 16u + lane] = sm_sc[lane][warp_id];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
        const int r = warp_id * 2 + sub_r;
        const int v = tile16 * 16 + r;
        if (v < vocab) {
            const float e_tot = ch_warp_sum_ru(err_sq[sub_r]);
            const float p_tot = ch_warp_sum_ru(proxy_sq[sub_r]);
            const float r_tot = ch_warp_sum_ru(r_sq[sub_r]);
            if (lane == 0) {
                if (bad_row[sub_r]) {
                    out_bounds[v] = make_float2(ch_pos_inf(), ch_pos_inf());
                } else {
                    const float err_norm = ch_sqrt_up_certified(e_tot);
                    const float P_v = ch_sqrt_up_certified(p_tot);
                    const float R_v = ch_sqrt_up_certified(r_tot);
                    const float round_margin = ch_fma_ru(3.8146973e-6f, R_v, ch_mul_ru(6.1035156e-5f, P_v));
                    const float B_v = ch_add_ru(err_norm, round_margin);
                    out_bounds[v] = make_float2(B_v, P_v);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Kernel 2: Stage 0 Activation 2-Term NVFP4 Quant + Certified `(nu, delta)`
//    Grid: `(M, 1)`, Block: `256` (`M <= 16`)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_prep_act_nvfp4_impl(
    int32_t act_mode,               // 0 = Ink2 `(x_q8_u128, x_sc64)`, 1 = F32 `float4`
    const void* x_ptr,
    const void* x_sc_ptr,
    const float* inv_chan_scale,    // [cols] exact `2^{-e_j}`
    uint2* out_x_codes_u64,         // [M, 2 * (cols / 16)]
    uint2* out_x_sc_u64,            // [M, cols / 64]
    float* out_x_gs,                // [M]
    float2* out_nu_delta,           // [M] `(nu_m, delta_m)`
    uint64_t* proxy_best_u64,       // [M] zeroed here
    int32_t* suspect_count,         // [M] zeroed here
    int32_t* retired_ctas,          // [M] zeroed here
    int32_t M,
    int32_t cols,
    int32_t fault_mode) {
    __shared__ float sm_wmax[8];
    __shared__ float sm_nu[8];
    __shared__ float sm_dl[8];
    __shared__ float sm_gtok[2];

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int nb16 = cols >> 4;
    const int n64 = cols >> 6;

    if (fault_mode == 2 && m == 0) {
        if (tid == 0) out_x_gs[M + 16384] = 1.0f;
        return;
    }

    if (tid == 0) {
        proxy_best_u64[m] = 0ULL;
        suspect_count[m] = 0;
        retired_ctas[m] = 0;
    }

    x_ptr = ch_pdl_in(x_ptr);
    x_sc_ptr = ch_pdl_in(x_sc_ptr);

    float xp[16];
    float bm = 0.0f;
    if (tid < nb16) {
        const float* ics = inv_chan_scale + tid * 16;
        if (act_mode == 0) {
            const uint4 xq = static_cast<const uint4*>(x_ptr)[static_cast<size_t>(m) * nb16 + tid];
            const float xs = static_cast<const float*>(x_sc_ptr)[static_cast<size_t>(m) * n64 + (tid >> 2)];
            const uint32_t words[4] = {xq.x, xq.y, xq.z, xq.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int j = w * 4 + b;
                    const float q = static_cast<float>(static_cast<int8_t>((words[w] >> (8 * b)) & 0xFFu));
                    const float v = __fmul_rn(q, xs) * ics[j];
                    xp[j] = v;
                    bm = fmaxf(bm, fabsf(v));
                }
            }
        } else {
            const float4* x4 = static_cast<const float4*>(x_ptr) + static_cast<size_t>(m) * (cols >> 2) + tid * 4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = x4[q];
                xp[4 * q + 0] = v.x * ics[4 * q + 0];
                xp[4 * q + 1] = v.y * ics[4 * q + 1];
                xp[4 * q + 2] = v.z * ics[4 * q + 2];
                xp[4 * q + 3] = v.w * ics[4 * q + 3];
                bm = fmaxf(bm, fmaxf(fmaxf(fabsf(xp[4 * q + 0]), fabsf(xp[4 * q + 1])),
                                     fmaxf(fabsf(xp[4 * q + 2]), fabsf(xp[4 * q + 3]))));
            }
        }
    }

    const float wmax = ch_warp_max(bm);
    if (lane == 0) sm_wmax[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float amax = (lane < 8) ? sm_wmax[lane] : 0.0f;
        amax = ch_warp_max(amax);
        if (lane == 0) {
            const bool finite_ok = (amax >= 0.0f) && (amax < 3.4e38f);
            const float g_tok = finite_ok ? (amax * (1.0f / 2688.0f)) : 0.0f;
            out_x_gs[m] = g_tok;
            sm_gtok[0] = finite_ok ? g_tok : -1.0f;
            sm_gtok[1] = (g_tok > 0.0f) ? ch_rcp(g_tok) : 0.0f;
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

    if (tid < nb16) {
        const uint8_t sb0 = ch_f32_to_ue4m3_clamped(bm * inv_g * (1.0f / 6.0f));
        const float u0_exact = ch_ue4m3_to_f32(sb0);
        const float sd0 = u0_exact * g_tok;
        const float inv0 = (sd0 > 0.0f) ? ch_rcp(sd0) : 0.0f;
        const uint2 w0 = ch_pack_e2m1_sub16(xp, inv0);

        float rem[16];
        float m2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            rem[j] = xp[j] - ch_unpack_e2m1_elem(w0, j) * sd0;
            m2 = fmaxf(m2, fabsf(rem[j]));
        }

        const uint8_t sb1 = ch_f32_to_ue4m3_clamped(m2 * inv_g * (1.0f / 6.0f));
        const float u1_exact = ch_ue4m3_to_f32(sb1);
        const float sd1 = u1_exact * g_tok;
        const float inv1 = (sd1 > 0.0f) ? ch_rcp(sd1) : 0.0f;
        const uint2 w1 = ch_pack_e2m1_sub16(rem, inv1);

        uint2* row_codes = out_x_codes_u64 + static_cast<size_t>(m) * (2 * nb16);
        const int ks64 = tid >> 2;
        const int sub4 = tid & 3;
        row_codes[(2 * ks64) * 4 + sub4] = w0;
        row_codes[(2 * ks64 + 1) * 4 + sub4] = w1;
        sb0_u = sb0;
        sb1_u = sb1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float p0_ex = ch_unpack_e2m1_elem(w0, j) * u0_exact;
            const float p1_ex = ch_unpack_e2m1_elem(w1, j) * u1_exact;
            const float t0_a = ch_mul_rd(p0_ex, g_tok);
            const float t0_b = ch_mul_ru(p0_ex, g_tok);
            const float t1_a = ch_mul_rd(p1_ex, g_tok);
            const float t1_b = ch_mul_ru(p1_ex, g_tok);
            const float t0_lo = (t0_a < t0_b) ? t0_a : t0_b;
            const float t0_hi = (t0_a < t0_b) ? t0_b : t0_a;
            const float t1_lo = (t1_a < t1_b) ? t1_a : t1_b;
            const float t1_hi = (t1_a < t1_b) ? t1_b : t1_a;

            const float tilde_lo = ch_sub_rd(t0_lo, -t1_lo);
            const float tilde_hi = ch_add_ru(t0_hi, t1_hi);
            const float err_lo = ch_sub_rd(xp[j], tilde_hi);
            const float err_hi = ch_sub_ru(xp[j], tilde_lo);
            const float abs_err = fmaxf(fabsf(err_lo), fabsf(err_hi));
            dl_sq = ch_fma_ru(abs_err, abs_err, dl_sq);

            const float abs_x = fabsf(xp[j]);
            const float abs_t = ch_add_ru(fmaxf(fabsf(t0_lo), fabsf(t0_hi)),
                                          fmaxf(fabsf(t1_lo), fabsf(t1_hi)));
            const float mag = fmaxf(abs_x, abs_t);
            nu_sq = ch_fma_ru(mag, mag, nu_sq);
        }
    }

    uint32_t pk0 = sb0_u | (__shfl_xor_sync(0xFFFFFFFFu, sb0_u, 1) << 8);
    pk0 |= __shfl_xor_sync(0xFFFFFFFFu, pk0, 2) << 16;
    uint32_t pk1 = sb1_u | (__shfl_xor_sync(0xFFFFFFFFu, sb1_u, 1) << 8);
    pk1 |= __shfl_xor_sync(0xFFFFFFFFu, pk1, 2) << 16;
    if (tid < nb16 && (lane & 3) == 0) {
        out_x_sc_u64[static_cast<size_t>(m) * n64 + (tid >> 2)] = make_uint2(pk0, pk1);
    }

    nu_sq = ch_warp_sum_ru(nu_sq);
    dl_sq = ch_warp_sum_ru(dl_sq);
    if (lane == 0) {
        sm_nu[warp_id] = nu_sq;
        sm_dl[warp_id] = dl_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t_nu = (lane < 8) ? sm_nu[lane] : 0.0f;
        float t_dl = (lane < 8) ? sm_dl[lane] : 0.0f;
        t_nu = ch_warp_sum_ru(t_nu);
        t_dl = ch_warp_sum_ru(t_dl);
        if (lane == 0) {
            if (g_flag < 0.0f) {
                out_nu_delta[m] = make_float2(ch_pos_inf(), ch_pos_inf());
            } else {
                out_nu_delta[m] = make_float2(ch_sqrt_up_certified(t_nu), ch_sqrt_up_certified(t_dl));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Kernel 3: Stage 1 `mxf4nvf4.m16n8k64` Proxy Scan + Fused Seed Reduction
//    Grid: `((v_tiles16 + 7) / 8, 1)`, Block: `256` (`8` warps = `128` rows/CTA)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_proxy_scan_mxf4_impl(
    const uint4* __restrict__ proxy_w_u128,     // [v_tiles16, n64, 32]
    const uint32_t* __restrict__ proxy_sc_u32,  // [v_tiles16, n64, 16]
    const float* __restrict__ row_scale,        // [vocab]
    const uint2* x_codes_u64,                   // [M, 2 * nb16] (`n64 * 8` `uint2`s)
    const uint2* x_sc_u64,                      // [M, n64]
    const float* x_gs,                          // [M]
    float* out_hat_d,                           // [M, vocab_stride]
    uint64_t* proxy_best_u64,                   // [M]
    int32_t vocab,
    int32_t vocab_stride,
    int32_t cols,
    int32_t M,
    int32_t fault_mode) {
    __shared__ uint32_t sm_x_codes[8][16][16];  // 8 stages * 16 tokens * 64 B = 8,192 B
    __shared__ uint2 sm_x_sc[8][16];            // 8 stages * 16 tokens *  8 B = 1,024 B
    __shared__ float sm_x_gs[16];               // 64 B
    __shared__ uint64_t sm_best[16][8];         // 1,024 B -> 10,304 B total (`5` CTAs/SM!)

    x_codes_u64 = ch_pdl_in(x_codes_u64);
    x_sc_u64 = ch_pdl_in(x_sc_u64);
    x_gs = ch_pdl_in(x_gs);
    proxy_best_u64 = ch_pdl_in_mut(proxy_best_u64);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;
    const int tile16 = blockIdx.x * 8 + warp_id;
    const int v_tiles16 = (vocab + 15) >> 4;
    const int n64 = cols >> 6;
    const int x_row_u128 = n64 * 4;

    if (fault_mode == 3 && blockIdx.x == 0) {
        if (tid == 0) out_hat_d[static_cast<size_t>(M) * vocab_stride + 16384] = 1.0f;
        return;
    }

    if (tid < 16) {
        sm_x_gs[tid] = (tid < M) ? x_gs[tid] : 0.0f;
    }
    for (int idx = tid; idx < 16 * 8; idx += 256) {
        sm_best[idx >> 3][idx & 7] = 0ULL;
    }
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const uint4* w_tile = (tile16 < v_tiles16)
        ? (proxy_w_u128 + static_cast<size_t>(tile16) * n64 * 32u)
        : nullptr;
    const uint32_t* sc_tile = (tile16 < v_tiles16)
        ? (proxy_sc_u32 + static_cast<size_t>(tile16) * n64 * 16u)
        : nullptr;
    const uint4* x_codes_u128 = reinterpret_cast<const uint4*>(x_codes_u64);

    for (int ks_base = 0; ks_base < n64; ks_base += 8) {
        const int chunk = ((n64 - ks_base) < 8) ? (n64 - ks_base) : 8;

        // Cooperatively stage `chunk` `K=64` stages of `x` (`M <= 16` rows, `4` `uint4`s per `(tok, stage)`):
        const int total_u128 = chunk * 16 * 4;
        for (int idx = tid; idx < total_u128; idx += 256) {
            const int st = idx >> 6;
            const int tok = (idx >> 2) & 15;
            const int q4 = idx & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok < M) {
                val = x_codes_u128[static_cast<size_t>(tok) * x_row_u128 + (ks_base + st) * 4 + q4];
            }
            *reinterpret_cast<uint4*>(&sm_x_codes[st][tok][q4 * 4]) = val;
        }
        const int total_sc = chunk * 16;
        for (int idx = tid; idx < total_sc; idx += 256) {
            const int st = idx >> 4;
            const int tok = idx & 15;
            sm_x_sc[st][tok] = (tok < M)
                ? x_sc_u64[static_cast<size_t>(tok) * n64 + ks_base + st]
                : make_uint2(0u, 0u);
        }
        __syncthreads();

        if (tile16 < v_tiles16) {
            uint4 wa_cur = w_tile[ks_base * 32 + lane];
            uint32_t raw_sc_cur = (lane < 16) ? sc_tile[ks_base * 16 + lane] : 0u;
            uint32_t wsfa_cur = __shfl_sync(0xFFFFFFFFu, raw_sc_cur, sfa_row);

            for (int st = 0; st < chunk; ++st) {
                uint4 wa_nxt = make_uint4(0u, 0u, 0u, 0u);
                uint32_t wsfa_nxt = 0u;
                if (st + 1 < chunk) {
                    const int ks_nxt = ks_base + st + 1;
                    wa_nxt = w_tile[ks_nxt * 32 + lane];
                    const uint32_t raw_sc_nxt = (lane < 16) ? sc_tile[ks_nxt * 16 + lane] : 0u;
                    wsfa_nxt = __shfl_sync(0xFFFFFFFFu, raw_sc_nxt, sfa_row);
                }

                // `nt = 0` (`tokens 0..7`):
                {
                    const int tok_row = g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        ch_mma_nvfp4_m16n8k64(
                            acc[0], wa_cur, b0, b1, wsfa_cur, sfb,
                            &sm_x_codes[st][0][0], &sm_x_sc[st][0], 0, u, lane);
                    }
                }
                // `nt = 1` (`tokens 8..15`) only when `M > 8`!
                if (M > 8) {
                    const int tok_row = 8 + g;
                    const uint2 xsc2 = sm_x_sc[st][tok_row];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint32_t b0 = sm_x_codes[st][tok_row][u * 8 + t];
                        const uint32_t b1 = sm_x_codes[st][tok_row][u * 8 + 4 + t];
                        const uint32_t sfb = (u == 0) ? xsc2.x : xsc2.y;
                        ch_mma_nvfp4_m16n8k64(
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

    if (tile16 < v_tiles16) {
        const int v0 = tile16 * 16 + g;
        const int v1 = v0 + 8;
        const float rs0 = (v0 < vocab) ? row_scale[v0] : 0.0f;
        const float rs1 = (v1 < vocab) ? row_scale[v1] : 0.0f;

        const int nt_lim = (M > 8) ? 2 : 1;
        for (int nt = 0; nt < nt_lim; ++nt) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = nt * 8 + 2 * t + c;
                uint64_t lane_key = 0ULL;
                if (tok < M) {
                    const float xgs = sm_x_gs[tok];
                    float* dst_row = out_hat_d + static_cast<size_t>(tok) * vocab_stride;
                    if (v0 < vocab) {
                        const float d0 = acc[nt][c] * (rs0 * xgs);
                        dst_row[v0] = d0;
                        const uint64_t k0 = ch_pack_lex_key(d0, v0);
                        if (k0 > lane_key) lane_key = k0;
                    }
                    if (v1 < vocab) {
                        const float d1 = acc[nt][2 + c] * (rs1 * xgs);
                        dst_row[v1] = d1;
                        const uint64_t k1 = ch_pack_lex_key(d1, v1);
                        if (k1 > lane_key) lane_key = k1;
                    }
                }
                // `tok` depends on `t = lane & 3` (`4` disjoint token pairs across `t = 0..3`);
                // reduce across the `8` `g`-groups (`mask = 16, 8, 4`) that share the same `t`!
                #pragma unroll
                for (int mask = 16; mask >= 4; mask >>= 1) {
                    const uint64_t other = ch_shfl_xor_u64(lane_key, mask);
                    if (other > lane_key) lane_key = other;
                }
                if (g == 0 && tok < M) {
                    sm_best[tok][warp_id] = lane_key;
                }
            }
        }
    }
    __syncthreads();

    // 1 single `atomicMax` per `(CTA, m)`:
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

// ----------------------------------------------------------------------------
// 7. Kernel 4: Stage 2 Exact Seed Evaluation + Certified Softcap Cutoff (`tau`)
//    Grid: `(1, M)`, Block: `256` (`8` warps)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_seed_cutoff_impl(
    int32_t mode,
    const void* __restrict__ w_ptr,
    const void* __restrict__ w_sc_ptr,
    const void* __restrict__ w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const uint64_t* proxy_best_u64, // [M]
    int32_t* out_seed_base,         // [M]
    float* out_tau,                 // [M]
    uint64_t* out_final_best_u64,   // [M]
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    __shared__ ChExactActSmem sm_act;
    __shared__ uint64_t sm_keys[9];

    x_ptr = ch_pdl_in(x_ptr);
    x_sc_ptr = ch_pdl_in(x_sc_ptr);
    proxy_best_u64 = ch_pdl_in(proxy_best_u64);

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (fault_mode == 4 && m == 0) {
        if (tid == 0) out_tau[16384] = 0.0f;
        return;
    }

    ch_stage_exact_act(mode, x_ptr, x_sc_ptr, m, cols, sm_act, tid);
    __syncthreads();

    const int32_t hat_v_raw = ch_unpack_lex_id(proxy_best_u64[m]);
    const int32_t hat_v = (hat_v_raw < 0) ? 0 : ((hat_v_raw >= vocab) ? (vocab - 1) : hat_v_raw);
    int32_t seed_base = hat_v & ~7;
    if (seed_base + 8 > vocab) {
        seed_base = (vocab > 8) ? (vocab - 8) : 0;
    }

    // Evaluate row `0` (in warp 0) so even all-NaN / degenerate inputs match baseline tie-break at `id = 0`,
    // plus all `8` exact rows `seed_base + warp_id` across the 8 warps!
    if (warp_id == 0) {
        const float s0 = ch_eval_exact_row_warp(mode, w_ptr, w_sc_ptr, w_bi_ptr, 0, cols, softcap, sm_act, lane);
        if (lane == 0) {
            sm_keys[0] = (s0 == s0) ? ch_pack_lex_key(s0, 0) : ch_pack_lex_key(-1.0e30f, 0);
        }
    }
    const int32_t cand_v = seed_base + warp_id;
    uint64_t cand_key = 0ULL;
    if (cand_v < vocab) {
        const float sc = ch_eval_exact_row_warp(mode, w_ptr, w_sc_ptr, w_bi_ptr, cand_v, cols, softcap, sm_act, lane);
        cand_key = ch_pack_lex_key(sc, cand_v);
    }
    if (lane == 0) {
        sm_keys[1 + warp_id] = cand_key;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = sm_keys[0];
        #pragma unroll
        for (int i = 1; i < 9; ++i) {
            if (sm_keys[i] > best_key) best_key = sm_keys[i];
        }
        out_seed_base[m] = seed_base;
        out_final_best_u64[m] = best_key;

        const float s_star = ch_ord_u32_to_float(static_cast<uint32_t>(best_key >> 32));
        float tau;
        if (!(s_star == s_star) || s_star <= -1.0e29f) {
            tau = ch_neg_inf();
        } else if (softcap <= 0.0f) {
            tau = s_star;
        } else {
            // `softcap_approx_cutoff_sound`: subtract >= 16 ULPs (`3.2e-5f` at `|s| <= 30`)
            // and binary-search `tau` in 32-bit ordered-float space such that `cap_hw(tau) < s_target`.
            const float margin = fmaxf(3.2e-5f, ch_mul_ru(16.0f * 1.1920929e-7f, fabsf(s_star)));
            const float s_target = ch_sub_rd(s_star, margin);
            const float cap_lo = ch_apply_softcap(-1024.0f, softcap);
            const float cap_hi = ch_apply_softcap(1024.0f, softcap);
            if (!(s_target > cap_lo)) {
                tau = ch_neg_inf();
            } else if (!(s_target < cap_hi)) {
                // `s_star` saturated at `+softcap`; search up to `+1024.0f`:
                uint32_t lo_o = ch_float_to_ord_u32(-1024.0f);
                uint32_t hi_o = ch_float_to_ord_u32(1024.0f);
                #pragma unroll
                for (int it = 0; it < 32; ++it) {
                    const uint32_t mid_o = lo_o + ((hi_o - lo_o) >> 1);
                    if (ch_apply_softcap(ch_ord_u32_to_float(mid_o), softcap) < s_target) {
                        lo_o = mid_o;
                    } else {
                        hi_o = mid_o;
                    }
                }
                const float cand_tau = ch_ord_u32_to_float(lo_o);
                tau = (ch_apply_softcap(cand_tau, softcap) < s_target) ? cand_tau : ch_neg_inf();
            } else {
                uint32_t lo_o = ch_float_to_ord_u32(-1024.0f);
                uint32_t hi_o = ch_float_to_ord_u32(1024.0f);
                #pragma unroll
                for (int it = 0; it < 32; ++it) {
                    const uint32_t mid_o = lo_o + ((hi_o - lo_o) >> 1);
                    if (ch_apply_softcap(ch_ord_u32_to_float(mid_o), softcap) < s_target) {
                        lo_o = mid_o;
                    } else {
                        hi_o = mid_o;
                    }
                }
                const float cand_tau = ch_ord_u32_to_float(lo_o);
                tau = (ch_apply_softcap(cand_tau, softcap) < s_target) ? cand_tau : ch_neg_inf();
            }
        }
        out_tau[m] = tau;
    }
}

// ----------------------------------------------------------------------------
// 8. Kernel 5: Stage 3 Outward-Rounded Ballot Prune (`cert_head_prune_ballot_impl`)
//    Grid: `((vocab + 1023) / 1024, M)`, Block: `256` (`0` B SMEM -> `120 KiB` L1!)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_prune_ballot_impl(
    const float* hat_d_buf,                 // [M, vocab_stride]
    const float2* __restrict__ bounds,      // [vocab] `(B_v, P_v)`
    const float2* nu_delta,                 // [M] `(nu_m, delta_m)`
    const float* tau_buf,                   // [M]
    const int32_t* seed_base,               // [M]
    int32_t* suspect_rows,                  // [M, kMaxSuspects]
    int32_t* suspect_count,                 // [M]
    int32_t vocab,
    int32_t vocab_stride,
    int32_t fault_mode) {
    hat_d_buf = ch_pdl_in(hat_d_buf);
    nu_delta = ch_pdl_in(nu_delta);
    tau_buf = ch_pdl_in(tau_buf);
    seed_base = ch_pdl_in(seed_base);
    suspect_count = ch_pdl_in_mut(suspect_count);
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    if (fault_mode == 5 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) suspect_count[16384] = 1;
        return;
    }

    const float2 nd = nu_delta[m];
    const float nu_m = nd.x;
    const float dl_m = nd.y;
    const float tau = tau_buf[m];
    const int32_t sb = seed_base[m];
    const float* hat_row = hat_d_buf + static_cast<size_t>(m) * vocab_stride;
    int32_t* sus_dst = suspect_rows + static_cast<size_t>(m) * kMaxSuspects;
    const int base_v = blockIdx.x * 1024 + tid;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = base_v + 256 * k;
        bool keep = false;
        if (v < vocab && v != 0 && !(v >= sb && v < sb + 8)) {
            const float hat_d = hat_row[v];
            const float2 bp = bounds[v];
            const float err = ch_add_ru(ch_fma_ru(nu_m, bp.x, ch_mul_ru(dl_m, bp.y)), 1.0e-5f);
            const float U = ch_add_ru(hat_d, err);
            // Strict `<` (`pruned_row_cannot_win_lex_argmax`): equal-score & NaN rows are NEVER pruned!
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
                if (slot < static_cast<int>(kMaxSuspects)) {
                    sus_dst[slot] = v;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Kernel 6: Stage 4 Exact Suspect Verification + Graph-Safe Overflow Fallback
//    Grid: `(64, M)`, Block: `256` (`8` warps/CTA = `512` warps/token)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void cert_head_exact_verify_impl(
    int32_t mode,
    const void* __restrict__ w_ptr,
    const void* __restrict__ w_sc_ptr,
    const void* __restrict__ w_bi_ptr,
    const void* x_ptr,
    const void* x_sc_ptr,
    const int32_t* suspect_rows,            // [M, kMaxSuspects]
    const int32_t* suspect_count,           // [M]
    uint64_t* final_best_u64,               // [M] seeded in Stage 2
    int32_t* retired_ctas,                  // [M] zeroed in Stage 0
    int32_t* out_tokens,                    // [M]
    int32_t* pos_ptr,                       // nullable
    int32_t pos_delta,
    int32_t vocab,
    int32_t cols,
    float softcap,
    int32_t fault_mode) {
    __shared__ ChExactActSmem sm_act;
    __shared__ uint64_t sm_warp_best[8];

    x_ptr = ch_pdl_in(x_ptr);
    x_sc_ptr = ch_pdl_in(x_sc_ptr);
    suspect_rows = ch_pdl_in(suspect_rows);
    suspect_count = ch_pdl_in(suspect_count);
    final_best_u64 = ch_pdl_in_mut(final_best_u64);
    retired_ctas = ch_pdl_in_mut(retired_ctas);
    pos_ptr = ch_pdl_in_mut(pos_ptr);

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = gridDim.x * 8;
    const int global_warp = blockIdx.x * 8 + warp_id;

    if (fault_mode == 6 && blockIdx.x == 0 && m == 0) {
        if (tid == 0) out_tokens[16384] = 0;
        return;
    }

    const int32_t cnt = suspect_count[m];
    uint64_t warp_best = 0ULL;

    if (cnt > 0) {
        ch_stage_exact_act(mode, x_ptr, x_sc_ptr, m, cols, sm_act, tid);
        __syncthreads();

        if (cnt <= static_cast<int32_t>(kMaxSuspects)) {
            const int32_t* sus = suspect_rows + static_cast<size_t>(m) * kMaxSuspects;
            for (int idx = global_warp; idx < cnt; idx += total_warps) {
                const int32_t v = sus[idx];
                if (v >= 0 && v < vocab) {
                    const float sc = ch_eval_exact_row_warp(
                        mode, w_ptr, w_sc_ptr, w_bi_ptr, v, cols, softcap, sm_act, lane);
                    const uint64_t key = ch_pack_lex_key(sc, v);
                    if (key > warp_best) warp_best = key;
                }
            }
        } else {
            // `stage4_graph_safe_fallback_exact`: device-side full-vocab scan with zero host sync!
            for (int32_t v = global_warp; v < vocab; v += total_warps) {
                const float sc = ch_eval_exact_row_warp(
                    mode, w_ptr, w_sc_ptr, w_bi_ptr, v, cols, softcap, sm_act, lane);
                const uint64_t key = ch_pack_lex_key(sc, v);
                if (key > warp_best) warp_best = key;
            }
        }
    }

    if (lane == 0) {
        sm_warp_best[warp_id] = warp_best;
    }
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
            out_tokens[m] = ch_unpack_lex_id(win_key);
            if (m == 0 && pos_ptr != nullptr) {
                *pos_ptr += pos_delta;
            }
        }
    }
}

} // namespace leansonic::cert_head
