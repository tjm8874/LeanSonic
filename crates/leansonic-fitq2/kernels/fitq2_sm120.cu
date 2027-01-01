// FITQ 2.0 Standalone CUDA Kernels (`crates/leansonic-fitq2/kernels/fitq2_sm120.cu`)
// Clean-room implementation from the CC BY 4.0 FITQ 2.0 Format Specification (`FORMAT.md`):
// - Zero LUTs, `STACK: 0`, `0 CALL.REL.NOINC`, `0 LDG.E.U8` / `0 LDG.E.S8` (all global loads >= 32-bit).
// - `fitq2_rht_quant_a8_block128`: Input Sylvester Hadamard `RHT` (`rot_in <= 1024`) + normative
//   Block-128 `A8` ties-to-even (`cvt.rni.sat.s32.f32`) emitting packed `uint32_t` (`int8x4`),
//   FP32 block scale, and `int32_t` block sum for the Factored-`centre` epilogue.
// - `fitq2_gemv_dp4a_m1`: `M = 1` Solo GEMV (`8` warps = `128` rows/CTA, `< 8 KiB` SMEM -> `120 KiB` L1),
//   2-instruction `__funnelshift_l` tail-biting window + SWAR nibble sum + `__dp4a` + fused in-SMEM
//   `rot_out <= 128` output Hadamard unrotation.
// - `fitq2_gemm_imma_s8`: `M = 2..64` Verify / Prefill GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//   on `sm_80..sm_121a`) with `0-ULP` integer & FP32 parity against `fitq2_gemv_dp4a_m1` and CPU reference.
// - `fitq2_plain8_gemm`: `kind = "plain8"` `uint32_t` (`^ 0x80808080u`) `dp4a` / `IMMA.16832` kernel.
// - `fitq2_int8row_embed_norm`: `kind = "int8row"` (`[V, D]` `int8` + FP16 row scales) embedding + RMSNorm.

#if !defined(__CUDACC_RTC__)
#include <stddef.h>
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

namespace fitq2 {

struct CodeMeta {
    uint8_t mode_id;  // 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
    uint8_t v;
    uint8_t l_bits;
    uint8_t ks_c;
    uint8_t f_bits;
    uint8_t sc;
    uint8_t delta;
    uint8_t w_words;
};

__device__ __forceinline__ CodeMeta get_code_meta(int code_id) {
    switch (code_id) {
        case 0:  return {19, 16, 32,  8, 0, 1, 0,  4}; // fq0p5
        case 1:  return {17, 16, 32, 12, 0, 1, 0,  6}; // fq0p75
        case 2:  return {16,  8, 32,  8, 0, 1, 0,  8}; // fq1
        case 3:  return { 1,  8, 32, 10, 0, 1, 0, 10}; // fq1p25
        case 4:  return { 1,  8, 32, 12, 0, 1, 0, 12}; // fq1p5
        case 5:  return { 1,  4, 32,  7, 0, 1, 0, 14}; // fq1p75
        case 6:  return { 2,  4, 32,  8, 0, 1, 0, 16}; // fq2
        case 7:  return { 2,  4, 32, 10, 0, 1, 0, 20}; // fq2p5
        case 8:  return { 1,  4, 32,  8, 1, 1, 8, 24}; // fq3
        case 9:  return { 1,  4, 24,  6, 2, 1, 4, 28}; // fq3p5
        case 10: return { 2,  4, 32,  8, 2, 1, 4, 32}; // fq4
        case 11: return { 2,  4, 32, 10, 2, 1, 4, 36}; // fq4p5
        case 12: return { 2,  4, 32,  8, 3, 4, 7, 40}; // fq5
        case 13: return { 2,  4, 24,  6, 4, 3, 4, 44}; // fq5p5
        default: return { 3,  4, 32,  8, 4, 3, 4, 48}; // fq6
    }
}

__device__ __forceinline__ uint32_t k0_const(int ph) {
    return (ph == 0) ? 0xA4B0A0D3u : ((ph == 1) ? 0x56A38BFBu : ((ph == 2) ? 0x67BC822Du : 0xED744423u));
}

__device__ __forceinline__ uint32_t k1_const(int ph) {
    return (ph == 0) ? 0xCA260199u : ((ph == 1) ? 0xE0A3BAE7u : ((ph == 2) ? 0x30541CA5u : 0x6764AA37u));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;\n" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;\n" : "=h"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ int32_t f32_round_rne_i8(float x) {
    int32_t r;
    asm("cvt.rni.s32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    if (r < -127) r = -127;
    if (r > 127) r = 127;
    return r;
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if __CUDA_ARCH__ >= 610
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;\n" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
#else
    int8_t a0 = static_cast<int8_t>(a & 0xFFu);
    int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFFu);
    int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFFu);
    int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFFu);
    int8_t b0 = static_cast<int8_t>(b & 0xFFu);
    int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFFu);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// Decodes one `int8x4` quad `q_idx` (`0..63`, where `q_idx = 4 * row_in_tile + col4`) from
// warp-staged `smem_tile[0 .. W - 1]`. Templated on `CODE_ID` (`0..14`) so every bit-shift,
// mask, word count, and mode branch collapses to compile-time constants (`0` spills, `0` LUTs).
template <int CODE_ID>
__device__ __forceinline__ uint32_t decode_tile_quad_s8x4_t(
    const uint32_t* smem_tile,
    const int q_idx) {
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr CodeMeta cm =
        (CODE_ID == 0)  ? CodeMeta{19, 16, 32,  8, 0, 1, 0,  4} :
        (CODE_ID == 1)  ? CodeMeta{17, 16, 32, 12, 0, 1, 0,  6} :
        (CODE_ID == 2)  ? CodeMeta{16,  8, 32,  8, 0, 1, 0,  8} :
        (CODE_ID == 3)  ? CodeMeta{ 1,  8, 32, 10, 0, 1, 0, 10} :
        (CODE_ID == 4)  ? CodeMeta{ 1,  8, 32, 12, 0, 1, 0, 12} :
        (CODE_ID == 5)  ? CodeMeta{ 1,  4, 32,  7, 0, 1, 0, 14} :
        (CODE_ID == 6)  ? CodeMeta{ 2,  4, 32,  8, 0, 1, 0, 16} :
        (CODE_ID == 7)  ? CodeMeta{ 2,  4, 32, 10, 0, 1, 0, 20} :
        (CODE_ID == 8)  ? CodeMeta{ 1,  4, 32,  8, 1, 1, 8, 24} :
        (CODE_ID == 9)  ? CodeMeta{ 1,  4, 24,  6, 2, 1, 4, 28} :
        (CODE_ID == 10) ? CodeMeta{ 2,  4, 32,  8, 2, 1, 4, 32} :
        (CODE_ID == 11) ? CodeMeta{ 2,  4, 32, 10, 2, 1, 4, 36} :
        (CODE_ID == 12) ? CodeMeta{ 2,  4, 32,  8, 3, 4, 7, 40} :
        (CODE_ID == 13) ? CodeMeta{ 2,  4, 24,  6, 4, 3, 4, 44} :
                          CodeMeta{ 3,  4, 32,  8, 4, 3, 4, 48};

    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int shift_q = (cm.v == 16) ? 2 : ((cm.v == 8) ? 1 : 0);
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int ns = 256 >> (shift_q + 2);
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int b_bits = ns * static_cast<int>(cm.ks_c);
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int wc = b_bits >> 5;

    const int step_t = q_idx >> shift_q;
    const int sub_q = q_idx & ((1 << shift_q) - 1);

    int s0 = (step_t + 1) * static_cast<int>(cm.ks_c) - static_cast<int>(cm.l_bits);
    if (s0 < 0) s0 += b_bits;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint32_t hi = smem_tile[j];
    const uint32_t lo = smem_tile[(j + 1 < wc) ? (j + 1) : 0];

    uint32_t st;
    if constexpr (cm.l_bits == 32) {
        st = __funnelshift_l(lo, hi, off);
    } else {
        const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        st = static_cast<uint32_t>((comb >> (40 - off)) & 0x00FFFFFFull);
    }

    const int ph = step_t & 3;
    const uint32_t a = st * k0_const(ph);
    const uint32_t b = st * k1_const(ph);

    uint32_t cw;
    if constexpr (cm.mode_id == 1) {
        const uint32_t x = (shift_q == 0 || sub_q == 0) ? a : b;
        cw = x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (cm.mode_id == 2) {
        cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
    } else if constexpr (cm.mode_id == 3) {
        cw = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    } else if constexpr (cm.mode_id == 16) {
        cw = (sub_q == 0) ? (a & 0x0F0F0F0Fu) : ((a >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (cm.mode_id == 17) {
        const uint32_t s = a - ((a >> 1) & 0x55555555u);
        cw = (s >> (2 * sub_q)) & 0x03030303u;
    } else {
        cw = (a >> (2 * sub_q)) & 0x03030303u;
    }

    uint32_t out4 = cw;
    if constexpr (cm.f_bits > 0) {
        const uint32_t* pw = smem_tile + wc;
        uint32_t fw = 0u;
        if constexpr (cm.f_bits == 1) {
            fw = (pw[step_t >> 3] >> (step_t & 7)) & 0x01010101u;
        } else if constexpr (cm.f_bits == 2) {
            fw = (pw[step_t >> 2] >> (2 * (step_t & 3))) & 0x03030303u;
        } else if constexpr (cm.f_bits == 3) {
            const int g = step_t >> 3;
            const int s = step_t & 7;
            const uint32_t u0 = pw[3 * g];
            const uint32_t u1 = pw[3 * g + 1];
            const uint32_t u2 = pw[3 * g + 2];
            if (s == 0) fw = u0 & 0x07070707u;
            else if (s == 1) fw = (u0 >> 3) & 0x07070707u;
            else if (s == 2) fw = u1 & 0x07070707u;
            else if (s == 3) fw = (u1 >> 3) & 0x07070707u;
            else if (s == 4) fw = u2 & 0x07070707u;
            else if (s == 5) fw = (u2 >> 3) & 0x07070707u;
            else if (s == 6) fw = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else fw = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        } else {
            fw = (pw[step_t >> 1] >> (4 * (step_t & 1))) & 0x0F0F0F0Fu;
        }
        out4 = static_cast<uint32_t>(cm.sc) * cw + static_cast<uint32_t>(cm.delta) * fw;
    }
    if constexpr (CODE_ID >= 12) {
        out4 ^= 0x80808080u;
    }
    return out4;
}

template <int CODE_ID>
__device__ __forceinline__ void decode_row4_s8x4_t(
    const uint32_t* smem_tile,
    const int row_in_tile,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2,
    uint32_t& w3) {
    const int q_base = row_in_tile << 2;
    w0 = decode_tile_quad_s8x4_t<CODE_ID>(smem_tile, q_base + 0);
    w1 = decode_tile_quad_s8x4_t<CODE_ID>(smem_tile, q_base + 1);
    w2 = decode_tile_quad_s8x4_t<CODE_ID>(smem_tile, q_base + 2);
    w3 = decode_tile_quad_s8x4_t<CODE_ID>(smem_tile, q_base + 3);
}

// Decodes one contiguous 16-weight row per thread (`ph = 0..3` compile-time constant + full `v=8/16` CSE)
// and transposes the 4 rows `(t0:grp, t0:grp+8, t1:grp, t1:grp+8)` across `tid_in_grp = 0..3` via an
// 8-instruction 4x4 butterfly into `IMMA.16832` `A`-fragments `(a0, a1, a2, a3)`.
template <int CODE_ID>
__device__ __forceinline__ void decode_imma_a_frag_s8_t(
    const uint32_t* warp_smem,
    int grp,
    int tid_in_grp,
    uint32_t& a0,
    uint32_t& a1,
    uint32_t& a2,
    uint32_t& a3) {
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int w_words =
        (CODE_ID == 0) ? 4 : (CODE_ID == 1) ? 6 : (CODE_ID == 2) ? 8 : (CODE_ID == 3) ? 10 :
        (CODE_ID == 4) ? 12 : (CODE_ID == 5) ? 14 : (CODE_ID == 6) ? 16 : (CODE_ID == 7) ? 20 :
        (CODE_ID == 8) ? 24 : (CODE_ID == 9) ? 28 : (CODE_ID == 10) ? 32 : (CODE_ID == 11) ? 36 :
        (CODE_ID == 12) ? 40 : (CODE_ID == 13) ? 44 : 48;
    const uint32_t* my_tile = warp_smem + ((tid_in_grp >> 1) * w_words);
    const int my_row = grp + ((tid_in_grp & 1) << 3);
    uint32_t v0, v1, v2, v3;
    decode_row4_s8x4_t<CODE_ID>(my_tile, my_row, v0, v1, v2, v3);

    const bool odd1 = (tid_in_grp & 1) != 0;
    uint32_t s0 = odd1 ? v0 : v1;
    uint32_t s1 = odd1 ? v2 : v3;
    s0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    const uint32_t u0 = odd1 ? s0 : v0;
    const uint32_t u1 = odd1 ? v1 : s0;
    const uint32_t u2 = odd1 ? s1 : v2;
    const uint32_t u3 = odd1 ? v3 : s1;

    const bool odd2 = (tid_in_grp & 2) != 0;
    uint32_t p0 = odd2 ? u0 : u2;
    uint32_t p1 = odd2 ? u1 : u3;
    p0 = __shfl_xor_sync(0xFFFFFFFFu, p0, 2);
    p1 = __shfl_xor_sync(0xFFFFFFFFu, p1, 2);
    a0 = odd2 ? p0 : u0;
    a1 = odd2 ? p1 : u1;
    a2 = odd2 ? u2 : p0;
    a3 = odd2 ? u3 : p1;
}

template <int CODE_ID>
__device__ __forceinline__ void gemv_loop_dp4a_t(
    const uint32_t* row_tile_base,
    uint32_t* warp_smem,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    int n_ablocks,
    int lane,
    int sub_half,
    int r_in_tile,
    float& acc_f32,
    float& sum_f32) {
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int w_words =
        (CODE_ID == 0) ? 4 : (CODE_ID == 1) ? 6 : (CODE_ID == 2) ? 8 : (CODE_ID == 3) ? 10 :
        (CODE_ID == 4) ? 12 : (CODE_ID == 5) ? 14 : (CODE_ID == 6) ? 16 : (CODE_ID == 7) ? 20 :
        (CODE_ID == 8) ? 24 : (CODE_ID == 9) ? 28 : (CODE_ID == 10) ? 32 : (CODE_ID == 11) ? 36 :
        (CODE_ID == 12) ? 40 : (CODE_ID == 13) ? 44 : 48;
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int n_vec4 = w_words >> 1; // 2..24 <= 32 lanes; 16B-aligned for every even kt!

    const int total_pairs = n_ablocks * 4;
    uint4* smem_v4 = reinterpret_cast<uint4*>(warp_smem);
    uint4 pref_v = {0u, 0u, 0u, 0u};
    if (total_pairs > 0 && lane < n_vec4) {
        pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base) + lane);
    }

    for (int b = 0; b < n_ablocks; ++b) {
        int32_t blk_i32 = 0;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int gp = b * 4 + pair;
            if (lane < n_vec4) {
                smem_v4[lane] = pref_v;
            }
            __syncwarp();

            // Issue next pair's 128-bit `LDG.E.128` BEFORE ALU decode so GDDR7 latency overlaps!
            if (gp + 1 < total_pairs && lane < n_vec4) {
                pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base + (gp + 1) * 2 * w_words) + lane);
            }

            const uint32_t* my_tile = warp_smem + sub_half * w_words;
            const int a_u32_base = (gp * 2 + sub_half) * 4;
            const uint4 a_vec = __ldg(reinterpret_cast<const uint4*>(a_q8_u32 + a_u32_base));
            uint32_t w0, w1, w2, w3;
            decode_row4_s8x4_t<CODE_ID>(my_tile, r_in_tile, w0, w1, w2, w3);
            blk_i32 = dp4a_s8(w0, a_vec.x, blk_i32);
            blk_i32 = dp4a_s8(w1, a_vec.y, blk_i32);
            blk_i32 = dp4a_s8(w2, a_vec.z, blk_i32);
            blk_i32 = dp4a_s8(w3, a_vec.w, blk_i32);
            __syncwarp();
        }
        blk_i32 += __shfl_xor_sync(0xFFFFFFFFu, blk_i32, 16);
        const float sc_b = __ldg(a_scale + b);
        const int32_t sum_b = __ldg(a_sum_i32 + b);
        acc_f32 = __fadd_rn(acc_f32, __fmul_rn(static_cast<float>(blk_i32), sc_b));
        sum_f32 = __fadd_rn(sum_f32, __fmul_rn(static_cast<float>(sum_b), sc_b));
    }
}

// Bank-conflict-free (`stride = 260 = 256 + 4` u32) + hoisted `CODE_ID` + vectorized `uint4` staging
// `M = 2..16` Verify `IMMA.16832` loop (`0-ULP` == `M = 1`!).
template <int CODE_ID>
__device__ __forceinline__ void gemm_loop_imma_m16_t(
    bool active_warp,
    const uint32_t* row_tile_base,
    uint32_t* warp_smem,
    uint32_t smem_a[16][260],
    float smem_sc[8][16],
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    int n_ablocks,
    int k_u32,
    int m_base,
    int m_cnt,
    int tid,
    int lane,
    int grp,
    int tid_in_grp,
    int c0,
    int c1,
    float f_lo[4],
    float f_hi[4]) {
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int w_words =
        (CODE_ID == 0) ? 4 : (CODE_ID == 1) ? 6 : (CODE_ID == 2) ? 8 : (CODE_ID == 3) ? 10 :
        (CODE_ID == 4) ? 12 : (CODE_ID == 5) ? 14 : (CODE_ID == 6) ? 16 : (CODE_ID == 7) ? 20 :
        (CODE_ID == 8) ? 24 : (CODE_ID == 9) ? 28 : (CODE_ID == 10) ? 32 : (CODE_ID == 11) ? 36 :
        (CODE_ID == 12) ? 40 : (CODE_ID == 13) ? 44 : 48;
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int n_vec4 = w_words >> 1;
    uint4* smem_v4 = reinterpret_cast<uint4*>(warp_smem);

    for (int b_base = 0; b_base < n_ablocks; b_base += 8) {
        const int chunk_blks = ((n_ablocks - b_base) < 8) ? (n_ablocks - b_base) : 8;
        const int chunk_v4 = chunk_blks * 8;
        for (int idx = tid; idx < 16 * 64; idx += 256) {
            const int tm = idx >> 6;
            const int tk4 = idx & 63;
            uint4 v = {0u, 0u, 0u, 0u};
            if (tm < m_cnt && tk4 < chunk_v4) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    a_q8_u32 + static_cast<size_t>(m_base + tm) * k_u32 + b_base * 32) + tk4);
            }
            reinterpret_cast<uint4*>(smem_a[tm])[tk4] = v;
        }
        if (tid < 128) {
            const int sub = tid >> 4;
            const int tm = tid & 15;
            smem_sc[sub][tm] = (sub < chunk_blks && tm < m_cnt)
                ? __ldg(a_scale + static_cast<size_t>(m_base + tm) * n_ablocks + b_base + sub)
                : 0.0f;
        }
        const int total_pairs = chunk_blks * 4;
        uint4 pref_v = {0u, 0u, 0u, 0u};
        if (active_warp && total_pairs > 0 && lane < n_vec4) {
            pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base + b_base * 8 * w_words) + lane);
        }
        __syncthreads();

        if (active_warp) {
            for (int sub = 0; sub < chunk_blks; ++sub) {
                int32_t d_lo[4] = {0, 0, 0, 0};
                int32_t d_hi[4] = {0, 0, 0, 0};

                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int lp = sub * 4 + pair;
                    if (lane < n_vec4) {
                        smem_v4[lane] = pref_v;
                    }
                    __syncwarp();

                    if (lp + 1 < total_pairs && lane < n_vec4) {
                        const int next_kt = b_base * 8 + (lp + 1) * 2;
                        pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base + next_kt * w_words) + lane);
                    }

                    uint32_t a0, a1, a2, a3;
                    decode_imma_a_frag_s8_t<CODE_ID>(warp_smem, grp, tid_in_grp, a0, a1, a2, a3);

                    const int k_off = sub * 32 + pair * 8;
#if __CUDA_ARCH__ >= 800
                    const uint32_t b0_lo = smem_a[grp][k_off + tid_in_grp];
                    const uint32_t b1_lo = smem_a[grp][k_off + 4 + tid_in_grp];
                    const uint32_t b0_hi = smem_a[grp + 8][k_off + tid_in_grp];
                    const uint32_t b1_hi = smem_a[grp + 8][k_off + 4 + tid_in_grp];

                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d_lo[0]), "=r"(d_lo[1]), "=r"(d_lo[2]), "=r"(d_lo[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo),
                          "r"(d_lo[0]), "r"(d_lo[1]), "r"(d_lo[2]), "r"(d_lo[3]));

                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d_hi[0]), "=r"(d_hi[1]), "=r"(d_hi[2]), "=r"(d_hi[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi),
                          "r"(d_hi[0]), "r"(d_hi[1]), "r"(d_hi[2]), "r"(d_hi[3]));
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)k_off;
#endif
                    __syncwarp();
                }

                const float sc_l0 = smem_sc[sub][c0], sc_l1 = smem_sc[sub][c1];
                const float sc_h0 = smem_sc[sub][8 + c0], sc_h1 = smem_sc[sub][8 + c1];
                f_lo[0] = __fadd_rn(f_lo[0], __fmul_rn(static_cast<float>(d_lo[0]), sc_l0));
                f_lo[1] = __fadd_rn(f_lo[1], __fmul_rn(static_cast<float>(d_lo[1]), sc_l1));
                f_lo[2] = __fadd_rn(f_lo[2], __fmul_rn(static_cast<float>(d_lo[2]), sc_l0));
                f_lo[3] = __fadd_rn(f_lo[3], __fmul_rn(static_cast<float>(d_lo[3]), sc_l1));

                f_hi[0] = __fadd_rn(f_hi[0], __fmul_rn(static_cast<float>(d_hi[0]), sc_h0));
                f_hi[1] = __fadd_rn(f_hi[1], __fmul_rn(static_cast<float>(d_hi[1]), sc_h1));
                f_hi[2] = __fadd_rn(f_hi[2], __fmul_rn(static_cast<float>(d_hi[2]), sc_h0));
                f_hi[3] = __fadd_rn(f_hi[3], __fmul_rn(static_cast<float>(d_hi[3]), sc_h1));
            }
        }
        __syncthreads();
    }
}

// `M_TILE = 64` (`8` `n=8` `IMMA.16832` tiles) Prefill loop: reuses each decoded `(a0, a1, a2, a3)`
// weight fragment across `64` tokens (`4x` less GDDR7 weight traffic & `4x` less bit-unpacking ALU,
// `0-ULP` == `M = 1` and `M = 16`!).
template <int CODE_ID, int T = 64>
__device__ __forceinline__ void gemm_loop_imma_m64_t(
    bool active_warp,
    const uint32_t* row_tile_base,
    uint32_t* warp_smem,
    uint32_t smem_a64[T][68],
    float smem_sc64[2][T],
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    int n_ablocks,
    int k_u32,
    int m_base,
    int m_cnt,
    int tid,
    int lane,
    int grp,
    int tid_in_grp,
    int c0,
    int c1,
    float f_acc[T / 8][4]) {
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int w_words =
        (CODE_ID == 0) ? 4 : (CODE_ID == 1) ? 6 : (CODE_ID == 2) ? 8 : (CODE_ID == 3) ? 10 :
        (CODE_ID == 4) ? 12 : (CODE_ID == 5) ? 14 : (CODE_ID == 6) ? 16 : (CODE_ID == 7) ? 20 :
        (CODE_ID == 8) ? 24 : (CODE_ID == 9) ? 28 : (CODE_ID == 10) ? 32 : (CODE_ID == 11) ? 36 :
        (CODE_ID == 12) ? 40 : (CODE_ID == 13) ? 44 : 48;
    // Lean theorem: `fitq2_code_words_even_vec4_1738`
    constexpr int n_vec4 = w_words >> 1;
    // Lean theorem: `fitq2_mt32_valid_row_coord_equiv_1741`
    constexpr int kH = T >> 3;
    // Lean theorem: `fitq2_mt32_valid_row_coord_equiv_1741`
    constexpr int kTShift = (T == 32) ? 5 : 6;
    uint4* smem_v4 = reinterpret_cast<uint4*>(warp_smem);

    for (int b_base = 0; b_base < n_ablocks; b_base += 2) {
        const int chunk_blks = ((n_ablocks - b_base) < 2) ? (n_ablocks - b_base) : 2;
        const int chunk_v4 = chunk_blks * 8;
        for (int idx = tid; idx < T * 16; idx += 256) {
            const int tm = idx >> 4;
            const int tk4 = idx & 15;
            uint4 v = {0u, 0u, 0u, 0u};
            if (tm < m_cnt && tk4 < chunk_v4) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    a_q8_u32 + static_cast<size_t>(m_base + tm) * k_u32 + b_base * 32) + tk4);
            }
            reinterpret_cast<uint4*>(smem_a64[tm])[tk4] = v;
        }
        if (tid < 2 * T) {
            const int sub = tid >> kTShift;
            const int tm = tid & (T - 1);
            smem_sc64[sub][tm] = (sub < chunk_blks && tm < m_cnt)
                ? __ldg(a_scale + static_cast<size_t>(m_base + tm) * n_ablocks + b_base + sub)
                : 0.0f;
        }
        const int total_pairs = chunk_blks * 4;
        uint4 pref_v = {0u, 0u, 0u, 0u};
        if (active_warp && total_pairs > 0 && lane < n_vec4) {
            pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base + b_base * 8 * w_words) + lane);
        }
        __syncthreads();

        if (active_warp) {
            for (int sub = 0; sub < chunk_blks; ++sub) {
                int32_t d_acc[kH][4];
                #pragma unroll
                for (int h = 0; h < kH; ++h) {
                    d_acc[h][0] = 0; d_acc[h][1] = 0; d_acc[h][2] = 0; d_acc[h][3] = 0;
                }

                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int lp = sub * 4 + pair;
                    if (lane < n_vec4) {
                        smem_v4[lane] = pref_v;
                    }
                    __syncwarp();

                    if (lp + 1 < total_pairs && lane < n_vec4) {
                        const int next_kt = b_base * 8 + (lp + 1) * 2;
                        pref_v = __ldg(reinterpret_cast<const uint4*>(row_tile_base + next_kt * w_words) + lane);
                    }

                    uint32_t a0, a1, a2, a3;
                    decode_imma_a_frag_s8_t<CODE_ID>(warp_smem, grp, tid_in_grp, a0, a1, a2, a3);

                    const int k_off = sub * 32 + pair * 8;
#if __CUDA_ARCH__ >= 800
                    #pragma unroll
                    for (int h = 0; h < kH; ++h) {
                        const uint32_t b0 = smem_a64[h * 8 + grp][k_off + tid_in_grp];
                        const uint32_t b1 = smem_a64[h * 8 + grp][k_off + 4 + tid_in_grp];
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=r"(d_acc[h][0]), "=r"(d_acc[h][1]), "=r"(d_acc[h][2]), "=r"(d_acc[h][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "r"(d_acc[h][0]), "r"(d_acc[h][1]), "r"(d_acc[h][2]), "r"(d_acc[h][3]));
                    }
#else
                    (void)a0; (void)a1; (void)a2; (void)a3; (void)k_off;
#endif
                    __syncwarp();
                }

                #pragma unroll
                for (int h = 0; h < kH; ++h) {
                    const float sc0 = smem_sc64[sub][h * 8 + c0];
                    const float sc1 = smem_sc64[sub][h * 8 + c1];
                    f_acc[h][0] = __fadd_rn(f_acc[h][0], __fmul_rn(static_cast<float>(d_acc[h][0]), sc0));
                    f_acc[h][1] = __fadd_rn(f_acc[h][1], __fmul_rn(static_cast<float>(d_acc[h][1]), sc1));
                    f_acc[h][2] = __fadd_rn(f_acc[h][2], __fmul_rn(static_cast<float>(d_acc[h][2]), sc0));
                    f_acc[h][3] = __fadd_rn(f_acc[h][3], __fmul_rn(static_cast<float>(d_acc[h][3]), sc1));
                }
            }
        }
        __syncthreads();
    }
}

// Exact IEEE-754 binary32 `1 / sqrt(rot)` for `rot = 2^k` (`1..4096`), 0 MUFU, 0-ULP vs CPU f64->f32!
__device__ __forceinline__ float inv_sqrt_pot(int rot) {
    switch (rot) {
        case 2:    return 0.7071067811865475f;
        case 4:    return 0.5f;
        case 8:    return 0.3535533905932738f;
        case 16:   return 0.25f;
        case 32:   return 0.1767766952966369f;
        case 64:   return 0.125f;
        case 128:  return 0.08838834764831845f;
        case 256:  return 0.0625f;
        case 512:  return 0.04419417382415922f;
        case 1024: return 0.03125f;
        case 2048: return 0.02209708691207961f;
        case 4096: return 0.015625f;
        default:   return 1.0f;
    }
}

// In-SMEM Sylvester Hadamard + `out_signs` unrotation across `128` rows for `rot_out in {16, 32, 64, 128}`
// Uses pure bit-shifts/masks (`0` integer `/` or `%` -> `0 CALL.REL.NOINC` in SASS!).
__device__ __forceinline__ void apply_smem_rht_out_128(
    float* smem_y128,
    const uint32_t* __restrict__ out_signs,
    int row_base,
    int n_rows,
    int rot_out,
    int tid) {
    if (rot_out <= 1 || rot_out > 128) return;
    const int half_rot = rot_out >> 1;
    const int half_mask = half_rot - 1;
    const int half_sh = __ffs(half_rot) - 1;
    const int rot_sh = half_sh + 1;
    __syncthreads();
    for (int sh = 0, h = 1; h < rot_out; ++sh, h <<= 1) {
        if (tid < 64) {
            const int blk = tid >> half_sh;
            const int rem = tid & half_mask;
            const int grp = rem >> sh;
            const int j = rem & (h - 1);
            const int i0 = (blk << rot_sh) + (grp << (sh + 1)) + j;
            const int i1 = i0 + h;
            const float u = smem_y128[i0];
            const float v = smem_y128[i1];
            smem_y128[i0] = __fadd_rn(u, v);
            smem_y128[i1] = __fsub_rn(u, v);
        }
        __syncthreads();
    }
    if (tid < 128) {
        const int r = row_base + tid;
        if (r < n_rows) {
            float v = __fmul_rn(smem_y128[tid], inv_sqrt_pot(rot_out));
            if (out_signs != nullptr) {
                const uint32_t sw = __ldg(out_signs + (r >> 5));
                if ((sw >> (r & 31)) & 1u) v = -v;
            }
            smem_y128[tid] = v;
        }
    }
    __syncthreads();
}

} // namespace fitq2

// -----------------------------------------------------------------------------
// 1. Input RHT (`rot_in <= 1024`) + Block-128 Dynamic `A8` Ties-to-Even Quantizer
//    Grid: `(K / rot_chunk, M, 1)`, Block: `256` (`rot_chunk = max(rot_in, 128)` up to `1024`)
//    Supports `x_is_fp16 == 0` (`float* x_in`) and `x_is_fp16 == 1` (`uint32_t*` packed FP16 pairs!).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fitq2_rht_quant_a8_block128(
    const void* __restrict__ x_in,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ a_q8_u32,
    float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum_i32,
    int32_t k_cols,
    int32_t rot_in,
    int32_t x_is_fp16) {
    __shared__ float smem_x[1024];
    __shared__ float smem_amax[4];

    const int chunk_w = (rot_in > 128) ? rot_in : 128;
    const int col_base = blockIdx.x * chunk_w;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (col_base >= k_cols) return;

    // Load `chunk_w` (`128..1024`, always even / multiple of 128) elements with >= 32-bit loads
    if (x_is_fp16) {
        const uint32_t* x_h2 = static_cast<const uint32_t*>(x_in) + (static_cast<size_t>(m) * k_cols + col_base) / 2;
        for (int i2 = tid; i2 < (chunk_w >> 1); i2 += 256) {
            const uint32_t h2 = __ldg(x_h2 + i2);
            float v0 = fitq2::fp16_bits_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu));
            float v1 = fitq2::fp16_bits_to_f32(static_cast<uint16_t>(h2 >> 16));
            if (rot_in > 1 && sign_in != nullptr) {
                const int c0 = col_base + 2 * i2;
                const uint32_t sw = __ldg(sign_in + (c0 >> 5));
                if ((sw >> (c0 & 31)) & 1u) v0 = -v0;
                if ((sw >> ((c0 + 1) & 31)) & 1u) v1 = -v1;
            }
            smem_x[2 * i2] = v0;
            smem_x[2 * i2 + 1] = v1;
        }
    } else {
        const float* x_f = static_cast<const float*>(x_in) + static_cast<size_t>(m) * k_cols + col_base;
        for (int i = tid; i < chunk_w; i += 256) {
            float v = __ldg(x_f + i);
            if (rot_in > 1 && sign_in != nullptr) {
                const int c = col_base + i;
                const uint32_t sw = __ldg(sign_in + (c >> 5));
                if ((sw >> (c & 31)) & 1u) v = -v;
            }
            smem_x[i] = v;
        }
    }
    __syncthreads();

    if (rot_in > 1) {
        const int half_rot = rot_in >> 1;
        const int half_mask = half_rot - 1;
        const int half_sh = __ffs(half_rot) - 1;
        const int rot_sh = half_sh + 1;
        for (int sh = 0, h = 1; h < rot_in; ++sh, h <<= 1) {
            for (int pair = tid; pair < (chunk_w >> 1); pair += 256) {
                const int blk = pair >> half_sh;
                const int rem = pair & half_mask;
                const int grp = rem >> sh;
                const int j = rem & (h - 1);
                const int i0 = (blk << rot_sh) + (grp << (sh + 1)) + j;
                const int i1 = i0 + h;
                const float u = smem_x[i0];
                const float v = smem_x[i1];
                smem_x[i0] = __fadd_rn(u, v);
                smem_x[i1] = __fsub_rn(u, v);
            }
            __syncthreads();
        }
        const float inv_sqrt = fitq2::inv_sqrt_pot(rot_in);
        for (int i = tid; i < chunk_w; i += 256) {
            smem_x[i] = __fmul_rn(smem_x[i], inv_sqrt);
        }
        __syncthreads();
    }

    // Quantize each 128-element sub-block in `chunk_w` (`1..8` sub-blocks) using 128 threads (`4` warps)
    const int n_sub = chunk_w >> 7;
    const int n_total_blocks = k_cols >> 7;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int sb = 0; sb < n_sub; ++sb) {
        const int off = sb * 128;
        float v = (tid < 128) ? fabsf(smem_x[off + tid]) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
            if (o > v) v = o;
        }
        if (tid < 128 && lane == 0) {
            smem_amax[warp_id] = v;
        }
        __syncthreads();

        float amax = smem_amax[0];
        if (smem_amax[1] > amax) amax = smem_amax[1];
        if (smem_amax[2] > amax) amax = smem_amax[2];
        if (smem_amax[3] > amax) amax = smem_amax[3];
        if (amax < 1e-8f) amax = 1e-8f;
        float inv_amax;
        asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(inv_amax) : "f"(amax));
        // 1 Newton-Raphson refinement step -> IEEE accuracy with 0 `CALL.REL.NOINC`!
        inv_amax = __fmul_rn(inv_amax, __fsub_rn(2.0f, __fmul_rn(amax, inv_amax)));
        const float s_inv = __fmul_rn(127.0f, inv_amax);

        // 32 threads (`tid < 32`) pack 4 `int8` lanes into one `uint32_t` (`0` byte stores!)
        int32_t quad_sum = 0;
        if (tid < 32) {
            const int32_t q0 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 0] * s_inv);
            const int32_t q1 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 1] * s_inv);
            const int32_t q2 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 2] * s_inv);
            const int32_t q3 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 3] * s_inv);
            quad_sum = q0 + q1 + q2 + q3;
            const uint32_t packed =
                (static_cast<uint32_t>(q0) & 0xFFu) |
                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            const size_t dst_idx = (static_cast<size_t>(m) * k_cols + col_base + off) / 4 + tid;
            a_q8_u32[dst_idx] = packed;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                quad_sum += __shfl_xor_sync(0xFFFFFFFFu, quad_sum, mask);
            }
            if (tid == 0) {
                const size_t b_idx = static_cast<size_t>(m) * n_total_blocks + ((col_base + off) >> 7);
                a_scale[b_idx] = __fmul_rn(amax, 0.007874015748031496f);
                a_sum_i32[b_idx] = quad_sum;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 2. `M = 1` Solo `dp4a` GEMV (`Block = 256` = `8` warps = `128` rows/CTA, `7,616 B` SMEM)
//    `streams_rm` is row-tile-major `[N/16, K/16, W]`.
//    `epilogue_mode`: `0` = write `float* y_out`, `1` = write FP16 `uint32_t* y_out` (for SwiGLU / attn).
// -----------------------------------------------------------------------------
namespace fitq2 {
__device__ __forceinline__ void cta_gemv_dp4a_m1_body(
    int local_bx,
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16,
    uint32_t smem_w[8][100],
    float smem_y[128]) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_half = lane >> 4;
    const int r_in_tile = lane & 15;

    const int cta_row_base = local_bx * 128;
    const int warp_tile_n = local_bx * 8 + warp_id;
    const int row = warp_tile_n * 16 + r_in_tile;
    const int n_ktiles = k_cols >> 4;
    const int n_ablocks = k_cols >> 7;

    const CodeMeta cm = get_code_meta(code_id);
    const int w_words = static_cast<int>(cm.w_words);
    const float eff_centre = (code_id >= 12) ? (centre - 128.0f) : centre;

    float acc_f32 = 0.0f;
    float sum_f32 = 0.0f;

    if (warp_tile_n * 16 < n_rows) {
        const uint32_t* row_tile_base =
            streams_rm + static_cast<size_t>(warp_tile_n) * n_ktiles * w_words;

        switch (code_id) {
            case 0:  gemv_loop_dp4a_t<0>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 1:  gemv_loop_dp4a_t<1>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 2:  gemv_loop_dp4a_t<2>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 3:  gemv_loop_dp4a_t<3>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 4:  gemv_loop_dp4a_t<4>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 5:  gemv_loop_dp4a_t<5>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 6:  gemv_loop_dp4a_t<6>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 7:  gemv_loop_dp4a_t<7>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 8:  gemv_loop_dp4a_t<8>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 9:  gemv_loop_dp4a_t<9>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 10: gemv_loop_dp4a_t<10>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 11: gemv_loop_dp4a_t<11>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 12: gemv_loop_dp4a_t<12>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            case 13: gemv_loop_dp4a_t<13>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
            default: gemv_loop_dp4a_t<14>(row_tile_base, smem_w[warp_id], a_q8_u32, a_scale, a_sum_i32, n_ablocks, lane, sub_half, r_in_tile, acc_f32, sum_f32); break;
        }

        if (sub_half == 0 && row < n_rows) {
            const float sr = __ldg(s_row + row);
            smem_y[warp_id * 16 + r_in_tile] =
                __fmul_rn(sr, __fmul_rn(unit, __fsub_rn(acc_f32, __fmul_rn(eff_centre, sum_f32))));
        } else if (sub_half == 0) {
            smem_y[warp_id * 16 + r_in_tile] = 0.0f;
        }
    } else if (sub_half == 0) {
        smem_y[warp_id * 16 + r_in_tile] = 0.0f;
    }

    if (rot_out > 1 && rot_out <= 128) {
        apply_smem_rht_out_128(smem_y, out_signs, cta_row_base, n_rows, rot_out, tid);
    } else {
        __syncthreads();
    }

    if (y_is_fp16) {
        if (tid < 64) {
            const int r0 = cta_row_base + 2 * tid;
            if (r0 < n_rows) {
                const uint16_t h0 = f32_to_fp16_bits(smem_y[2 * tid]);
                const uint16_t h1 = (r0 + 1 < n_rows) ? f32_to_fp16_bits(smem_y[2 * tid + 1]) : 0u;
                static_cast<uint32_t*>(y_out)[r0 >> 1] =
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            }
        }
    } else {
        if (tid < 128) {
            const int r = cta_row_base + tid;
            if (r < n_rows) {
                static_cast<float*>(y_out)[r] = smem_y[tid];
            }
        }
    }
}
} // namespace fitq2

extern "C" __global__ __launch_bounds__(256, 2) void fitq2_gemv_dp4a_m1(
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_y[128];
    fitq2::cta_gemv_dp4a_m1_body(
        blockIdx.x, streams_rm, s_row, out_signs, a_q8_u32, a_scale, a_sum_i32,
        y_out, n_rows, k_cols, code_id, unit, centre, rot_out, y_is_fp16, smem_w, smem_y);
}

// Grouped 2..4-projection `M = 1` Solo `dp4a` GEMV (e.g. `[Q, K, V, Gate]` or `[Gate, Up]`)
// sharing `(a_q8_u32, a_scale, a_sum_i32, k_cols)`, where every sub-matrix `g < n_groups` has
// `n_rows_g % 128 == 0` (`cta_end_g = sum_{j<=g}(n_rows_j / 128)`). `0-ULP` == separate launches!
struct Fitq2Group4Args {
    const uint32_t* streams_rm[4];
    const float* s_row[4];
    const uint32_t* out_signs[4];
    void* y_out[4];
    int32_t n_rows[4];
    int32_t y_row_stride[4];
    int32_t cta_end[4];
    int32_t code_id[4];
    float unit[4];
    float centre[4];
    int32_t rot_out[4];
};

extern "C" __global__ __launch_bounds__(256, 2) void fitq2_grouped4_gemv_dp4a_m1(
    Fitq2Group4Args grp_args,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    int32_t k_cols,
    int32_t n_groups,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_y[128];
    const int bx = blockIdx.x;
    int g = 0;
    while (g + 1 < n_groups && bx >= grp_args.cta_end[g]) ++g;
    const int local_bx = bx - ((g > 0) ? grp_args.cta_end[g - 1] : 0);
    fitq2::cta_gemv_dp4a_m1_body(
        local_bx,
        grp_args.streams_rm[g],
        grp_args.s_row[g],
        grp_args.out_signs[g],
        a_q8_u32,
        a_scale,
        a_sum_i32,
        grp_args.y_out[g],
        grp_args.n_rows[g],
        k_cols,
        grp_args.code_id[g],
        grp_args.unit[g],
        grp_args.centre[g],
        grp_args.rot_out[g],
        y_is_fp16,
        smem_w,
        smem_y);
}

// -----------------------------------------------------------------------------
// 3. `M = 2..16` Verify (`M_TILE = 16`) & `M >= 17` Prefill (`M_TILE = 64`) `s8 × s8` Tensor Core
//    `IMMA.16832` GEMMs (`0-ULP` == `M = 1`!, `<= 21,888 B` SMEM -> `2 CTAs/SM`, `64 KiB` L1!).
// -----------------------------------------------------------------------------
namespace fitq2 {

union Fitq2ImmaM16Smem {
    struct {
        alignas(16) uint32_t a[16][260];
        float sc[8][16];
    } k;
    float y[16][128];
};

union Fitq2ImmaM32Smem {
    struct {
        alignas(16) uint32_t a[32][68];
        float sc[2][32];
    } k;
    float y[16][128];
};

union Fitq2ImmaM64Smem {
    struct {
        alignas(16) uint32_t a[64][68];
        float sc[2][64];
    } k;
    float y[16][128];
};

__device__ __forceinline__ void store_epilogue_y16(
    float smem_y[16][128],
    const uint32_t* __restrict__ out_signs,
    void* __restrict__ y_out,
    int cta_row_base,
    int n_rows,
    int y_row_stride,
    int m_out_base,
    int sub_cnt,
    int rot_out,
    int y_is_fp16,
    int tid) {
    if (rot_out > 1 && rot_out <= 128) {
        const float inv_sqrt = inv_sqrt_pot(rot_out);
        const int half_rot = rot_out >> 1;
        const int half_mask = half_rot - 1;
        const int half_sh = __ffs(half_rot) - 1;
        const int rot_sh = half_sh + 1;
        for (int tm = 0; tm < sub_cnt; ++tm) {
            for (int sh = 0, h = 1; h < rot_out; ++sh, h <<= 1) {
                if (tid < 64) {
                    const int blk = tid >> half_sh;
                    const int rem = tid & half_mask;
                    const int g2 = rem >> sh;
                    const int j = rem & (h - 1);
                    const int i0 = (blk << rot_sh) + (g2 << (sh + 1)) + j;
                    const int i1 = i0 + h;
                    const float u = smem_y[tm][i0];
                    const float v = smem_y[tm][i1];
                    smem_y[tm][i0] = __fadd_rn(u, v);
                    smem_y[tm][i1] = __fsub_rn(u, v);
                }
                __syncthreads();
            }
            if (tid < 128) {
                const int r = cta_row_base + tid;
                if (r < n_rows) {
                    float v = __fmul_rn(smem_y[tm][tid], inv_sqrt);
                    if (out_signs != nullptr) {
                        const uint32_t sw = __ldg(out_signs + (r >> 5));
                        if ((sw >> (r & 31)) & 1u) v = -v;
                    }
                    smem_y[tm][tid] = v;
                }
            }
            __syncthreads();
        }
    }

    for (int tm = 0; tm < sub_cnt; ++tm) {
        if (y_is_fp16) {
            if (tid < 64) {
                const int r0 = cta_row_base + 2 * tid;
                if (r0 < n_rows) {
                    const uint16_t h0 = f32_to_fp16_bits(smem_y[tm][2 * tid]);
                    const uint16_t h1 = (r0 + 1 < n_rows) ? f32_to_fp16_bits(smem_y[tm][2 * tid + 1]) : 0u;
                    const size_t dst = (static_cast<size_t>(m_out_base + tm) * y_row_stride + r0) >> 1;
                    static_cast<uint32_t*>(y_out)[dst] =
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
            }
        } else {
            if (tid < 128) {
                const int r = cta_row_base + tid;
                if (r < n_rows) {
                    static_cast<float*>(y_out)[static_cast<size_t>(m_out_base + tm) * y_row_stride + r] =
                        smem_y[tm][tid];
                }
            }
        }
    }
}

__device__ __forceinline__ void cta_gemm_imma_s8_body(
    int local_bx,
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t y_row_stride,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16,
    uint32_t smem_w[8][100],
    float smem_tok_sum[16],
    Fitq2ImmaM16Smem& u_smem) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int cta_row_base = local_bx * 128;
    const int warp_tile_n = local_bx * 8 + warp_id;
    const int m_base = blockIdx.y * 16;
    const int m_cnt = ((m_tokens - m_base) < 16) ? (m_tokens - m_base) : 16;
    if (m_cnt <= 0) return;

    const int n_ktiles = k_cols >> 4;
    const int n_ablocks = k_cols >> 7;
    const int k_u32 = k_cols >> 2;
    const CodeMeta cm = get_code_meta(code_id);
    const int w_words = static_cast<int>(cm.w_words);
    const float eff_centre = (code_id >= 12) ? (centre - 128.0f) : centre;

    // Precompute `sum_b (a_sum * a_scale)` in exact sequential `b = 0..n_ablocks-1` order (`0-ULP` == `M = 1`!)
    if (tid < 16) {
        float ts = 0.0f;
        if (tid < m_cnt) {
            const size_t base_bi = static_cast<size_t>(m_base + tid) * n_ablocks;
            for (int b = 0; b < n_ablocks; ++b) {
                ts = __fadd_rn(ts, __fmul_rn(
                    static_cast<float>(__ldg(a_sum_i32 + base_bi + b)),
                    __ldg(a_scale + base_bi + b)));
            }
        }
        smem_tok_sum[tid] = ts;
    }

    float f_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float f_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int c0 = 2 * tid_in_grp;
    const int c1 = c0 + 1;
    const bool active_warp = (warp_tile_n * 16 < n_rows);
    const uint32_t* row_tile_base =
        streams_rm + static_cast<size_t>(warp_tile_n) * n_ktiles * w_words;

    switch (code_id) {
        case 0:  gemm_loop_imma_m16_t<0>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 1:  gemm_loop_imma_m16_t<1>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 2:  gemm_loop_imma_m16_t<2>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 3:  gemm_loop_imma_m16_t<3>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 4:  gemm_loop_imma_m16_t<4>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 5:  gemm_loop_imma_m16_t<5>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 6:  gemm_loop_imma_m16_t<6>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 7:  gemm_loop_imma_m16_t<7>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 8:  gemm_loop_imma_m16_t<8>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 9:  gemm_loop_imma_m16_t<9>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 10: gemm_loop_imma_m16_t<10>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 11: gemm_loop_imma_m16_t<11>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 12: gemm_loop_imma_m16_t<12>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        case 13: gemm_loop_imma_m16_t<13>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
        default: gemm_loop_imma_m16_t<14>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_lo, f_hi); break;
    }

    for (int idx = tid; idx < 16 * 128; idx += 256) {
        u_smem.y[idx >> 7][idx & 127] = 0.0f;
    }
    __syncthreads();

    if (active_warp) {
        const int r0 = warp_tile_n * 16 + grp;
        const int r1 = r0 + 8;
        const float sr0 = (r0 < n_rows) ? __ldg(s_row + r0) : 0.0f;
        const float sr1 = (r1 < n_rows) ? __ldg(s_row + r1) : 0.0f;
        const int lc0 = warp_id * 16 + grp;
        const int lc1 = lc0 + 8;
        const float s_lo0 = smem_tok_sum[c0];
        const float s_lo1 = smem_tok_sum[c1];
        const float s_hi0 = smem_tok_sum[8 + c0];
        const float s_hi1 = smem_tok_sum[8 + c1];

        if (r0 < n_rows) {
            u_smem.y[c0][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_lo[0], __fmul_rn(eff_centre, s_lo0))));
            u_smem.y[c1][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_lo[1], __fmul_rn(eff_centre, s_lo1))));
            u_smem.y[8 + c0][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_hi[0], __fmul_rn(eff_centre, s_hi0))));
            u_smem.y[8 + c1][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_hi[1], __fmul_rn(eff_centre, s_hi1))));
        }
        if (r1 < n_rows) {
            u_smem.y[c0][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_lo[2], __fmul_rn(eff_centre, s_lo0))));
            u_smem.y[c1][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_lo[3], __fmul_rn(eff_centre, s_lo1))));
            u_smem.y[8 + c0][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_hi[2], __fmul_rn(eff_centre, s_hi0))));
            u_smem.y[8 + c1][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_hi[3], __fmul_rn(eff_centre, s_hi1))));
        }
    }
    __syncthreads();

    store_epilogue_y16(
        u_smem.y, out_signs, y_out, cta_row_base, n_rows, y_row_stride, m_base, m_cnt, rot_out, y_is_fp16, tid);
}

template <int T = 64, typename SmemU = Fitq2ImmaM64Smem>
__device__ __forceinline__ void cta_gemm_imma_s8_mt64_body(
    int local_bx,
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t y_row_stride,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16,
    uint32_t smem_w[8][100],
    float smem_tok_sum[T],
    SmemU& u_smem) {
    // Lean theorem: `fitq2_mt32_valid_row_coord_equiv_1741`
    constexpr int kH = T >> 3;
    // Lean theorem: `fitq2_mt32_valid_row_coord_equiv_1741`
    constexpr int kPasses = T >> 4;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int cta_row_base = local_bx * 128;
    const int warp_tile_n = local_bx * 8 + warp_id;
    const int m_base = blockIdx.y * T;
    const int m_cnt = ((m_tokens - m_base) < T) ? (m_tokens - m_base) : T;
    if (m_cnt <= 0) return;

    const int n_ktiles = k_cols >> 4;
    const int n_ablocks = k_cols >> 7;
    const int k_u32 = k_cols >> 2;
    const CodeMeta cm = get_code_meta(code_id);
    const int w_words = static_cast<int>(cm.w_words);
    const float eff_centre = (code_id >= 12) ? (centre - 128.0f) : centre;

    if (tid < T) {
        float ts = 0.0f;
        if (tid < m_cnt) {
            const size_t base_bi = static_cast<size_t>(m_base + tid) * n_ablocks;
            for (int b = 0; b < n_ablocks; ++b) {
                ts = __fadd_rn(ts, __fmul_rn(
                    static_cast<float>(__ldg(a_sum_i32 + base_bi + b)),
                    __ldg(a_scale + base_bi + b)));
            }
        }
        smem_tok_sum[tid] = ts;
    }

    float f_acc[kH][4];
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        f_acc[h][0] = 0.0f; f_acc[h][1] = 0.0f; f_acc[h][2] = 0.0f; f_acc[h][3] = 0.0f;
    }

    const int c0 = 2 * tid_in_grp;
    const int c1 = c0 + 1;
    const bool active_warp = (warp_tile_n * 16 < n_rows);
    const uint32_t* row_tile_base =
        streams_rm + static_cast<size_t>(warp_tile_n) * n_ktiles * w_words;

    switch (code_id) {
        case 0:  gemm_loop_imma_m64_t<0, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 1:  gemm_loop_imma_m64_t<1, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 2:  gemm_loop_imma_m64_t<2, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 3:  gemm_loop_imma_m64_t<3, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 4:  gemm_loop_imma_m64_t<4, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 5:  gemm_loop_imma_m64_t<5, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 6:  gemm_loop_imma_m64_t<6, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 7:  gemm_loop_imma_m64_t<7, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 8:  gemm_loop_imma_m64_t<8, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 9:  gemm_loop_imma_m64_t<9, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 10: gemm_loop_imma_m64_t<10, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 11: gemm_loop_imma_m64_t<11, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 12: gemm_loop_imma_m64_t<12, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        case 13: gemm_loop_imma_m64_t<13, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
        default: gemm_loop_imma_m64_t<14, T>(active_warp, row_tile_base, smem_w[warp_id], u_smem.k.a, u_smem.k.sc, a_q8_u32, a_scale, n_ablocks, k_u32, m_base, m_cnt, tid, lane, grp, tid_in_grp, c0, c1, f_acc); break;
    }

    const int r0 = warp_tile_n * 16 + grp;
    const int r1 = r0 + 8;
    const float sr0 = (active_warp && r0 < n_rows) ? __ldg(s_row + r0) : 0.0f;
    const float sr1 = (active_warp && r1 < n_rows) ? __ldg(s_row + r1) : 0.0f;
    const int lc0 = warp_id * 16 + grp;
    const int lc1 = lc0 + 8;

    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int tok_off = pass * 16;
        if (tok_off < m_cnt) {
            const int sub_cnt = ((m_cnt - tok_off) < 16) ? (m_cnt - tok_off) : 16;
            for (int idx = tid; idx < 16 * 128; idx += 256) {
                u_smem.y[idx >> 7][idx & 127] = 0.0f;
            }
            __syncthreads();

            if (active_warp) {
                const int h_lo = pass * 2;
                const int h_hi = h_lo + 1;
                const float s_lo0 = smem_tok_sum[tok_off + c0];
                const float s_lo1 = smem_tok_sum[tok_off + c1];
                const float s_hi0 = smem_tok_sum[tok_off + 8 + c0];
                const float s_hi1 = smem_tok_sum[tok_off + 8 + c1];

                if (r0 < n_rows) {
                    u_smem.y[c0][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_acc[h_lo][0], __fmul_rn(eff_centre, s_lo0))));
                    u_smem.y[c1][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_acc[h_lo][1], __fmul_rn(eff_centre, s_lo1))));
                    u_smem.y[8 + c0][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_acc[h_hi][0], __fmul_rn(eff_centre, s_hi0))));
                    u_smem.y[8 + c1][lc0] = __fmul_rn(sr0, __fmul_rn(unit, __fsub_rn(f_acc[h_hi][1], __fmul_rn(eff_centre, s_hi1))));
                }
                if (r1 < n_rows) {
                    u_smem.y[c0][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_acc[h_lo][2], __fmul_rn(eff_centre, s_lo0))));
                    u_smem.y[c1][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_acc[h_lo][3], __fmul_rn(eff_centre, s_lo1))));
                    u_smem.y[8 + c0][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_acc[h_hi][2], __fmul_rn(eff_centre, s_hi0))));
                    u_smem.y[8 + c1][lc1] = __fmul_rn(sr1, __fmul_rn(unit, __fsub_rn(f_acc[h_hi][3], __fmul_rn(eff_centre, s_hi1))));
                }
            }
            __syncthreads();

            store_epilogue_y16(
                u_smem.y, out_signs, y_out, cta_row_base, n_rows, y_row_stride,
                m_base + tok_off, sub_cnt, rot_out, y_is_fp16, tid);
            __syncthreads();
        }
    }
}

} // namespace fitq2

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
// Lean theorem: `fitq2_code_words_even_vec4_1738`
#define FITQ2_IMMA_LAUNCH_BOUNDS __launch_bounds__(256, 1)
#else
// Lean theorem: `fitq2_code_words_even_vec4_1738`
#define FITQ2_IMMA_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#endif

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_gemm_imma_s8(
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t y_row_stride,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[16];
    __shared__ fitq2::Fitq2ImmaM16Smem u_smem;
    fitq2::cta_gemm_imma_s8_body(
        blockIdx.x, streams_rm, s_row, out_signs, a_q8_u32, a_scale, a_sum_i32,
        y_out, n_rows, k_cols, m_tokens, y_row_stride, code_id, unit, centre, rot_out, y_is_fp16,
        smem_w, smem_tok_sum, u_smem);
}

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_grouped4_gemm_imma_s8(
    Fitq2Group4Args grp_args,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t n_groups,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[16];
    __shared__ fitq2::Fitq2ImmaM16Smem u_smem;
    const int bx = blockIdx.x;
    int g = 0;
    while (g + 1 < n_groups && bx >= grp_args.cta_end[g]) ++g;
    const int local_bx = bx - ((g > 0) ? grp_args.cta_end[g - 1] : 0);
    fitq2::cta_gemm_imma_s8_body(
        local_bx,
        grp_args.streams_rm[g],
        grp_args.s_row[g],
        grp_args.out_signs[g],
        a_q8_u32,
        a_scale,
        a_sum_i32,
        grp_args.y_out[g],
        grp_args.n_rows[g],
        k_cols,
        m_tokens,
        grp_args.y_row_stride[g],
        grp_args.code_id[g],
        grp_args.unit[g],
        grp_args.centre[g],
        grp_args.rot_out[g],
        y_is_fp16,
        smem_w,
        smem_tok_sum,
        u_smem);
}

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_gemm_imma_s8_mt32(
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t y_row_stride,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[32];
    __shared__ fitq2::Fitq2ImmaM32Smem u_smem;
    fitq2::cta_gemm_imma_s8_mt64_body<32, fitq2::Fitq2ImmaM32Smem>(
        blockIdx.x, streams_rm, s_row, out_signs, a_q8_u32, a_scale, a_sum_i32,
        y_out, n_rows, k_cols, m_tokens, y_row_stride, code_id, unit, centre, rot_out, y_is_fp16,
        smem_w, smem_tok_sum, u_smem);
}

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_grouped4_gemm_imma_s8_mt32(
    Fitq2Group4Args grp_args,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t n_groups,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[32];
    __shared__ fitq2::Fitq2ImmaM32Smem u_smem;
    const int bx = blockIdx.x;
    int g = 0;
    while (g + 1 < n_groups && bx >= grp_args.cta_end[g]) ++g;
    const int local_bx = bx - ((g > 0) ? grp_args.cta_end[g - 1] : 0);
    fitq2::cta_gemm_imma_s8_mt64_body<32, fitq2::Fitq2ImmaM32Smem>(
        local_bx,
        grp_args.streams_rm[g],
        grp_args.s_row[g],
        grp_args.out_signs[g],
        a_q8_u32,
        a_scale,
        a_sum_i32,
        grp_args.y_out[g],
        grp_args.n_rows[g],
        k_cols,
        m_tokens,
        grp_args.y_row_stride[g],
        grp_args.code_id[g],
        grp_args.unit[g],
        grp_args.centre[g],
        grp_args.rot_out[g],
        y_is_fp16,
        smem_w,
        smem_tok_sum,
        u_smem);
}

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_gemm_imma_s8_mt64(
    const uint32_t* __restrict__ streams_rm,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    void* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t y_row_stride,
    int32_t code_id,
    float unit,
    float centre,
    int32_t rot_out,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[64];
    __shared__ fitq2::Fitq2ImmaM64Smem u_smem;
    fitq2::cta_gemm_imma_s8_mt64_body(
        blockIdx.x, streams_rm, s_row, out_signs, a_q8_u32, a_scale, a_sum_i32,
        y_out, n_rows, k_cols, m_tokens, y_row_stride, code_id, unit, centre, rot_out, y_is_fp16,
        smem_w, smem_tok_sum, u_smem);
}

extern "C" __global__ FITQ2_IMMA_LAUNCH_BOUNDS void fitq2_grouped4_gemm_imma_s8_mt64(
    Fitq2Group4Args grp_args,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    int32_t k_cols,
    int32_t m_tokens,
    int32_t n_groups,
    int32_t y_is_fp16) {
    __shared__ alignas(16) uint32_t smem_w[8][100];
    __shared__ float smem_tok_sum[64];
    __shared__ fitq2::Fitq2ImmaM64Smem u_smem;
    const int bx = blockIdx.x;
    int g = 0;
    while (g + 1 < n_groups && bx >= grp_args.cta_end[g]) ++g;
    const int local_bx = bx - ((g > 0) ? grp_args.cta_end[g - 1] : 0);
    fitq2::cta_gemm_imma_s8_mt64_body(
        local_bx,
        grp_args.streams_rm[g],
        grp_args.s_row[g],
        grp_args.out_signs[g],
        a_q8_u32,
        a_scale,
        a_sum_i32,
        grp_args.y_out[g],
        grp_args.n_rows[g],
        k_cols,
        m_tokens,
        grp_args.y_row_stride[g],
        grp_args.code_id[g],
        grp_args.unit[g],
        grp_args.centre[g],
        grp_args.rot_out[g],
        y_is_fp16,
        smem_w,
        smem_tok_sum,
        u_smem);
}

// -----------------------------------------------------------------------------
// 4. `kind = "plain8"` (`U8` `[N, K]` loaded as `uint32_t ^ 0x80808080u`, `0 LDG.E.U8`!)
//    Grid: `(ceil(N / 8), M, 1)`, Block: `256` (`8` warps = `8` rows/CTA)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fitq2_plain8_gemm_dp4a(
    const uint32_t* __restrict__ q_u32,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    const uint32_t* __restrict__ a_q8_u32,
    const float* __restrict__ a_scale,
    const int32_t* __restrict__ a_sum_i32,
    float* __restrict__ y_out,
    int32_t n_rows,
    int32_t k_cols,
    int32_t y_row_stride) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int m = blockIdx.y;
    if (row >= n_rows) return;

    const int n_ablocks = k_cols >> 7;
    const int k_u32 = k_cols >> 2;
    const uint32_t* row_q = q_u32 + static_cast<size_t>(row) * k_u32;
    const uint32_t* tok_a = a_q8_u32 + static_cast<size_t>(m) * k_u32;

    float acc_f32 = 0.0f;
    float sum_f32 = 0.0f;
    for (int b = 0; b < n_ablocks; ++b) {
        const uint32_t qw = __ldg(row_q + b * 32 + lane) ^ 0x80808080u;
        const uint32_t aw = __ldg(tok_a + b * 32 + lane);
        int32_t dot = fitq2::dp4a_s8(qw, aw, 0);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        }
        const float sc = __ldg(a_scale + static_cast<size_t>(m) * n_ablocks + b);
        const int32_t sb = __ldg(a_sum_i32 + static_cast<size_t>(m) * n_ablocks + b);
        acc_f32 = __fadd_rn(acc_f32, __fmul_rn(static_cast<float>(dot), sc));
        sum_f32 = __fadd_rn(sum_f32, __fmul_rn(static_cast<float>(sb), sc));
    }
    if (lane == 0) {
        float v = __ldg(s_row + row) * (acc_f32 + 0.5f * sum_f32);
        if (out_signs != nullptr) {
            const uint32_t sw = __ldg(out_signs + (row >> 5));
            if ((sw >> (row & 31)) & 1u) v = -v;
        }
        y_out[static_cast<size_t>(m) * y_row_stride + row] = v;
    }
}

// -----------------------------------------------------------------------------
// 5. Fallback Output Unrotation for `rot_out > 128` (`256..4096`), Grid: `(N / rot_out, M, 1)`
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void fitq2_rht_out_wide_f32(
    float* __restrict__ y_io,
    const uint32_t* __restrict__ out_signs,
    int32_t n_rows,
    int32_t y_row_stride,
    int32_t rot_out) {
    __shared__ float smem[4096];
    const int row_base = blockIdx.x * rot_out;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (row_base >= n_rows) return;

    float* row_p = y_io + static_cast<size_t>(m) * y_row_stride + row_base;
    for (int i = tid; i < rot_out; i += 256) {
        smem[i] = row_p[i];
    }
    __syncthreads();

    for (int sh = 0, h = 1; h < rot_out; ++sh, h <<= 1) {
        for (int pair = tid; pair < (rot_out >> 1); pair += 256) {
            const int grp = pair >> sh;
            const int j = pair & (h - 1);
            const int i0 = (grp << (sh + 1)) + j;
            const int i1 = i0 + h;
            const float u = smem[i0];
            const float v = smem[i1];
            smem[i0] = __fadd_rn(u, v);
            smem[i1] = __fsub_rn(u, v);
        }
        __syncthreads();
    }

    const float inv_sqrt = fitq2::inv_sqrt_pot(rot_out);
    for (int i = tid; i < rot_out; i += 256) {
        const int r = row_base + i;
        float v = __fmul_rn(smem[i], inv_sqrt);
        if (out_signs != nullptr) {
            const uint32_t sw = __ldg(out_signs + (r >> 5));
            if ((sw >> (r & 31)) & 1u) v = -v;
        }
        row_p[i] = v;
    }
}

// -----------------------------------------------------------------------------
// 6. `kind = "int8row"` Embedding Lookup + Weightless RMSNorm (`Muse-Glimmer` `embed_tokens`)
//    Grid: `(1, M, 1)`, Block: `256`. Supports `tok_ids_opt != nullptr` or `step_meta[0]` (CUDA Graph!).
//    Loads `int8` rows as `uint32_t` (`0 LDG.E.U8`!) and FP16 scales via `uint32_t` (`0 LDG.E.U16`!).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fitq2_int8row_embed_rmsnorm_f32(
    const uint32_t* __restrict__ q_u32,
    const uint32_t* __restrict__ scales_f16x2,
    const int32_t* __restrict__ step_meta,
    const int32_t* __restrict__ tok_ids_opt,
    float* __restrict__ out_f32,
    int32_t d_cols,
    float eps) {
    __shared__ float smem_sq[8];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int tok = (tok_ids_opt != nullptr) ? __ldg(tok_ids_opt + m) : __ldg(step_meta);
    const uint32_t sc_pair = __ldg(scales_f16x2 + (tok >> 1));
    const uint16_t sc_h = static_cast<uint16_t>((tok & 1) ? (sc_pair >> 16) : (sc_pair & 0xFFFFu));
    const float sc = fitq2::fp16_bits_to_f32(sc_h);

    const int d_u32 = d_cols >> 2;
    const uint32_t* row_q = q_u32 + static_cast<size_t>(tok) * d_u32;
    float* dst = out_f32 + static_cast<size_t>(m) * d_cols;

    float sq_sum = 0.0f;
    for (int i4 = tid; i4 < d_u32; i4 += 256) {
        const uint32_t w = __ldg(row_q + i4) ^ 0x80808080u;
        const float v0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * sc;
        const float v1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * sc;
        const float v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * sc;
        const float v3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * sc;
        sq_sum += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        dst[4 * i4 + 0] = v0;
        dst[4 * i4 + 1] = v1;
        dst[4 * i4 + 2] = v2;
        dst[4 * i4 + 3] = v3;
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, mask);
    }
    if (lane == 0) smem_sq[warp_id] = sq_sum;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_sq += smem_sq[w];
    float inv_d;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(inv_d) : "f"(static_cast<float>(d_cols)));
    inv_d = __fmul_rn(inv_d, __fsub_rn(2.0f, __fmul_rn(static_cast<float>(d_cols), inv_d)));
    const float inv_rms = rsqrtf(total_sq * inv_d + eps);

    for (int i = tid; i < d_cols; i += 256) {
        dst[i] *= inv_rms;
    }
}

namespace fitq2 {

__device__ __forceinline__ float bf16x2_lane_to_f32(const uint32_t* __restrict__ w_bf16x2, int idx) {
    const uint32_t pair = __ldg(w_bf16x2 + (idx >> 1));
    const uint32_t b16 = (idx & 1) ? (pair >> 16) : (pair & 0xFFFFu);
    return __int_as_float(static_cast<int>(b16 << 16));
}

__device__ __forceinline__ float fast_rcp_nr1(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return __fmul_rn(r, __fsub_rn(2.0f, __fmul_rn(x, r)));
}

__device__ __forceinline__ float fast_silu(float g) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(-g * 1.4426950408889634f));
    return g * fast_rcp_nr1(1.0f + e);
}

// Quantizes `smem_x[0..d_cols-1]` (`d_cols % 128 == 0`, `rot_in <= 128`) in-place via `RHT_in` + `A8`
__device__ __forceinline__ void rht128_quant_a8_from_smem(
    float* smem_x,
    float* smem_amax,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ a_q8_u32,
    float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum_i32,
    int m,
    int d_cols,
    int rot_in,
    int tid) {
    if (rot_in > 1 && sign_in != nullptr) {
        for (int i = tid; i < d_cols; i += 256) {
            const uint32_t sw = __ldg(sign_in + (i >> 5));
            if ((sw >> (i & 31)) & 1u) smem_x[i] = -smem_x[i];
        }
    }
    __syncthreads();

    const int n_blks = d_cols >> 7;
    if (rot_in > 1) {
        const int half_rot = rot_in >> 1;
        const int half_mask = half_rot - 1;
        const int half_sh = __ffs(half_rot) - 1;
        const int rot_sh = half_sh + 1;
        const int total_pairs = d_cols >> 1;
        for (int sh = 0, h = 1; h < rot_in; ++sh, h <<= 1) {
            for (int pair = tid; pair < total_pairs; pair += 256) {
                const int blk = pair >> half_sh;
                const int rem = pair & half_mask;
                const int grp = rem >> sh;
                const int j = rem & (h - 1);
                const int i0 = (blk << rot_sh) + (grp << (sh + 1)) + j;
                const int i1 = i0 + h;
                const float u = smem_x[i0];
                const float v = smem_x[i1];
                smem_x[i0] = __fadd_rn(u, v);
                smem_x[i1] = __fsub_rn(u, v);
            }
            __syncthreads();
        }
        const float inv_sqrt = inv_sqrt_pot(rot_in);
        for (int i = tid; i < d_cols; i += 256) {
            smem_x[i] = __fmul_rn(smem_x[i], inv_sqrt);
        }
        __syncthreads();
    }

    // 8 warps process 8 blocks of 128 in parallel per outer step!
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int b = warp_id; b < n_blks; b += 8) {
        const int off = b * 128;
        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float av = fabsf(smem_x[off + 4 * lane + e]);
            if (av > amax) amax = av;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, mask);
            if (o > amax) amax = o;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        const float s_inv = __fmul_rn(127.0f, fast_rcp_nr1(amax));

        const int32_t q0 = f32_round_rne_i8(smem_x[off + 4 * lane + 0] * s_inv);
        const int32_t q1 = f32_round_rne_i8(smem_x[off + 4 * lane + 1] * s_inv);
        const int32_t q2 = f32_round_rne_i8(smem_x[off + 4 * lane + 2] * s_inv);
        const int32_t q3 = f32_round_rne_i8(smem_x[off + 4 * lane + 3] * s_inv);
        int32_t quad_sum = q0 + q1 + q2 + q3;
        const uint32_t packed =
            (static_cast<uint32_t>(q0) & 0xFFu) |
            ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
            ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
            ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
        a_q8_u32[(static_cast<size_t>(m) * d_cols + off) / 4 + lane] = packed;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            quad_sum += __shfl_xor_sync(0xFFFFFFFFu, quad_sum, mask);
        }
        if (lane == 0) {
            const size_t bi = static_cast<size_t>(m) * n_blks + b;
            a_scale[bi] = __fmul_rn(amax, 0.007874015748031496f);
            a_sum_i32[bi] = quad_sum;
        }
    }
    (void)smem_amax;
}

} // namespace fitq2

// -----------------------------------------------------------------------------
// 7. Fused (Centered)RMSNorm + `RHT_in (<= 128)` + Block-128 Dynamic `A8` (`d_cols <= 7168`)
//    Grid: `(1, M, 1)`, Block: `256` (`28,704 B <= 31,744 B` SMEM -> `2` CTAs/SM, `64 KiB` L1!).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void fitq2_rmsnorm_rht_quant_a8_f32(
    const float* __restrict__ x_in,
    const uint32_t* __restrict__ w_bf16x2,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ a_q8_u32,
    float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum_i32,
    int32_t d_cols,
    int32_t rot_in,
    float eps,
    int32_t centered) {
    __shared__ float smem_x[7168];
    __shared__ float smem_sq[8];

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = x_in + static_cast<size_t>(m) * d_cols;

    float sq = 0.0f;
    for (int i = tid; i < d_cols; i += 256) {
        const float v = __ldg(x_row + i);
        smem_x[i] = v;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += smem_sq[w];
    const float inv_rms = rsqrtf(tot * fitq2::fast_rcp_nr1(static_cast<float>(d_cols)) + eps);
    const float bias = centered ? 1.0f : 0.0f;
    for (int i = tid; i < d_cols; i += 256) {
        smem_x[i] = smem_x[i] * inv_rms * (bias + fitq2::bf16x2_lane_to_f32(w_bf16x2, i));
    }
    __syncthreads();

    fitq2::rht128_quant_a8_from_smem(
        smem_x, smem_sq, sign_in, a_q8_u32, a_scale, a_sum_i32, m, d_cols, rot_in, tid);
}

// -----------------------------------------------------------------------------
// 8. Fused `post_ln(branch)` + `residual += normed` + Optional `pre_ln(residual) + RHT_in + A8`
//    Grid: `(1, M, 1)`, Block: `256` (`28,704 B` SMEM -> `2` CTAs/SM, `64 KiB` L1!).
//    When `pre_w_bf16x2 == nullptr` (e.g. after Layer 51 FFN), performs ONLY `post_ln + res_add`.
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void fitq2_post_norm_res_add_prenorm_rht_quant_a8(
    const float* __restrict__ branch_in,
    const uint32_t* __restrict__ post_w_bf16x2,
    float post_eps,
    float* __restrict__ residual_io,
    const uint32_t* __restrict__ pre_w_bf16x2,
    float pre_eps,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ a_q8_u32,
    float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum_i32,
    int32_t d_cols,
    int32_t rot_in) {
    __shared__ float smem_x[7168];
    __shared__ float smem_sq[8];

    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* br = branch_in + static_cast<size_t>(m) * d_cols;
    float* res = residual_io + static_cast<size_t>(m) * d_cols;

    float sq_post = 0.0f;
    for (int i = tid; i < d_cols; i += 256) {
        const float v = __ldg(br + i);
        smem_x[i] = v;
        sq_post = fmaf(v, v, sq_post);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq_post += __shfl_xor_sync(0xFFFFFFFFu, sq_post, mask);
    }
    if (lane == 0) smem_sq[warp_id] = sq_post;
    __syncthreads();

    float tot_post = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_post += smem_sq[w];
    const float inv_d = fitq2::fast_rcp_nr1(static_cast<float>(d_cols));
    const float ir_post = rsqrtf(tot_post * inv_d + post_eps);

    float sq_pre = 0.0f;
    for (int i = tid; i < d_cols; i += 256) {
        const float updated = res[i] + smem_x[i] * ir_post * (1.0f + fitq2::bf16x2_lane_to_f32(post_w_bf16x2, i));
        res[i] = updated;
        if (pre_w_bf16x2 != nullptr) {
            smem_x[i] = updated;
            sq_pre = fmaf(updated, updated, sq_pre);
        }
    }
    if (pre_w_bf16x2 == nullptr) return;

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq_pre += __shfl_xor_sync(0xFFFFFFFFu, sq_pre, mask);
    }
    __syncthreads();
    if (lane == 0) smem_sq[warp_id] = sq_pre;
    __syncthreads();

    float tot_pre = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_pre += smem_sq[w];
    const float ir_pre = rsqrtf(tot_pre * inv_d + pre_eps);
    for (int i = tid; i < d_cols; i += 256) {
        smem_x[i] = smem_x[i] * ir_pre * (1.0f + fitq2::bf16x2_lane_to_f32(pre_w_bf16x2, i));
    }
    __syncthreads();

    fitq2::rht128_quant_a8_from_smem(
        smem_x, smem_sq, sign_in, a_q8_u32, a_scale, a_sum_i32, m, d_cols, rot_in, tid);
}

// -----------------------------------------------------------------------------
// 9. Fused `SwiGLU(gate_f32, up_f32)` + `RHT_in (<= 1024)` + Block-128 Dynamic `A8`
//    Grid: `(inter_cols / max(rot_in, 128), M, 1)`, Block: `256` (`4,112 B` SMEM -> `8 KiB` carveout!).
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fitq2_swiglu_f32_rht_quant_a8(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ a_q8_u32,
    float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum_i32,
    int32_t inter_cols,
    int32_t rot_in) {
    __shared__ float smem_x[1024];
    __shared__ float smem_amax[4];

    const int chunk_w = (rot_in > 128) ? rot_in : 128;
    const int col_base = blockIdx.x * chunk_w;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (col_base >= inter_cols) return;

    const float* g_row = gate_in + static_cast<size_t>(m) * inter_cols + col_base;
    const float* u_row = up_in + static_cast<size_t>(m) * inter_cols + col_base;
    for (int i = tid; i < chunk_w; i += 256) {
        float v = fitq2::fast_silu(__ldg(g_row + i)) * __ldg(u_row + i);
        if (rot_in > 1 && sign_in != nullptr) {
            const int c = col_base + i;
            const uint32_t sw = __ldg(sign_in + (c >> 5));
            if ((sw >> (c & 31)) & 1u) v = -v;
        }
        smem_x[i] = v;
    }
    __syncthreads();

    if (rot_in > 1) {
        const int half_rot = rot_in >> 1;
        const int half_mask = half_rot - 1;
        const int half_sh = __ffs(half_rot) - 1;
        const int rot_sh = half_sh + 1;
        for (int sh = 0, h = 1; h < rot_in; ++sh, h <<= 1) {
            for (int pair = tid; pair < (chunk_w >> 1); pair += 256) {
                const int blk = pair >> half_sh;
                const int rem = pair & half_mask;
                const int grp = rem >> sh;
                const int j = rem & (h - 1);
                const int i0 = (blk << rot_sh) + (grp << (sh + 1)) + j;
                const int i1 = i0 + h;
                const float u = smem_x[i0];
                const float v = smem_x[i1];
                smem_x[i0] = __fadd_rn(u, v);
                smem_x[i1] = __fsub_rn(u, v);
            }
            __syncthreads();
        }
        const float inv_sqrt = fitq2::inv_sqrt_pot(rot_in);
        for (int i = tid; i < chunk_w; i += 256) {
            smem_x[i] = __fmul_rn(smem_x[i], inv_sqrt);
        }
        __syncthreads();
    }

    const int n_sub = chunk_w >> 7;
    const int n_total_blocks = inter_cols >> 7;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int sb = 0; sb < n_sub; ++sb) {
        const int off = sb * 128;
        float v = (tid < 128) ? fabsf(smem_x[off + tid]) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
            if (o > v) v = o;
        }
        if (tid < 128 && lane == 0) smem_amax[warp_id] = v;
        __syncthreads();

        float amax = smem_amax[0];
        if (smem_amax[1] > amax) amax = smem_amax[1];
        if (smem_amax[2] > amax) amax = smem_amax[2];
        if (smem_amax[3] > amax) amax = smem_amax[3];
        if (amax < 1e-8f) amax = 1e-8f;
        const float s_inv = __fmul_rn(127.0f, fitq2::fast_rcp_nr1(amax));

        if (tid < 32) {
            const int32_t q0 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 0] * s_inv);
            const int32_t q1 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 1] * s_inv);
            const int32_t q2 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 2] * s_inv);
            const int32_t q3 = fitq2::f32_round_rne_i8(smem_x[off + 4 * tid + 3] * s_inv);
            int32_t quad_sum = q0 + q1 + q2 + q3;
            const uint32_t packed =
                (static_cast<uint32_t>(q0) & 0xFFu) |
                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            a_q8_u32[(static_cast<size_t>(m) * inter_cols + col_base + off) / 4 + tid] = packed;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                quad_sum += __shfl_xor_sync(0xFFFFFFFFu, quad_sum, mask);
            }
            if (tid == 0) {
                const size_t bi = static_cast<size_t>(m) * n_total_blocks + ((col_base + off) >> 7);
                a_scale[bi] = __fmul_rn(amax, 0.007874015748031496f);
                a_sum_i32[bi] = quad_sum;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 10. In-place Logit Multiplier + Tanh Softcapping (`logits[i] = softcap * tanh(logits[i] * mult / softcap)`)
// -----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void fitq2_softcap_logits_f32(
    float* __restrict__ logits_io,
    int32_t total_elems,
    float mult_div_softcap,
    float softcap) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < total_elems) {
        float t;
        asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(logits_io[idx] * mult_div_softcap));
        logits_io[idx] = softcap * t;
    }
}
