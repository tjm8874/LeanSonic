// LeanSonic — Muse-Glimmer 1.5 DFlash-2 Assistant Blackwell (`sm_120a`) Kernels (Clean-Room)
// Governed by `spec/LeanSonic/Proofs/MuseGlimmer.lean`:
//   - 5 layers, hidden_size=6656, intermediate_size=19968, 32 Q / 8 KV, head_dim=128
//   - All layers sliding_attention (window=2048, RoPE theta=500000), bidirectional on draft block
//   - target_layer_ids = [1, 13, 25, 37, 49], fc: W4A16_NVFP4 [6656, 33280]
//   - attention_conv / mlp_conv: base_kernel BF16 [2, 2, 6656], kernel_projection BF16 [1664, 6656]
//   - candidate_selector: hidden_projection BF16 [256, 6656], pred/succ codebooks BF16 [202048, 256]

#if !defined(__CUDACC_RTC__)
#include "include/leansonic_verified.cuh"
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

namespace {

__device__ __forceinline__ float df_fast_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float df_fast_rope_freq(int two_i) {
    // 500000^(-two_i / 128) = exp2(-two_i * log2(500000) / 128)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(-static_cast<float>(two_i) * 0.14790287944784511f));
    return y;
}

static constexpr int kDfD          = 6656;
static constexpr int kDfInter      = 19968;
static constexpr int kDfHeads      = 32;
static constexpr int kDfKvHeads    = 8;
static constexpr int kDfHeadDim    = 128;
static constexpr int kDfQDim       = 4096;
static constexpr int kDfKvDim      = 1024;
static constexpr int kDfVocab      = 202048;
static constexpr int kDfBlock      = 16;
static constexpr int kDfSwaWindow  = 2048;
static constexpr int kDfSwaRing    = 2112;
static constexpr int kDfGroups     = 416;   // 6656 / 16
static constexpr int kDfDynDim     = 1664;  // 4 * 416
static constexpr int kDfRank       = 256;
static constexpr int kDfTopK       = 16;
static constexpr int kDfChunks     = 40;    // ceil(202048 / 40) = 5052 <= 20 * 256 = 5120
static constexpr float kDfEps      = 1.0e-5f;
static constexpr float kDfAttnScale = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float kDfRopeTheta = 500000.0f;
static constexpr float kDfOutMult   = 0.19611613513818404f;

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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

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
    float* __restrict__ h_out) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = (row == 0) ? anchor_tok : mask_tok;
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
    if (t > 0) {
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
    if (t > 0) {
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
    uint16_t* __restrict__ k_cache,       // [2112, 8, 128] BF16
    uint16_t* __restrict__ v_cache,       // [2112, 8, 128] BF16
    int pos_base) {
    const int kv_h = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int i    = static_cast<int>(threadIdx.x);
    const int pos  = pos_base + b;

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

extern "C" __global__ void mg_df2_block_qk_prep(
    float* __restrict__ q_io,             // [16, 32, 128]
    float* __restrict__ k_io,             // [16, 8, 128]
    const uint16_t* __restrict__ q_norm,  // [128] BF16
    const uint16_t* __restrict__ k_norm,  // [128] BF16
    int pos_base) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int i   = static_cast<int>(threadIdx.x);
    const int pos = pos_base + b;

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
// 8. Top-16 Extraction per Draft Row (`rows = 15`, `vocab = 202048`)
//    Stage 1: Grid `(15, 40)`, Block `256` -> `part[15, 40, 32]` (16 vals + 16 ids).
//    Stage 2: Grid `(15, 1)`, Block `32` -> `cand[15, 32]` (16 ids + 16 vals as bits).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) mg_df2_top16_part(
    const float* __restrict__ logits,  // [15, 202048] (raw * output_multiplier)
    float* __restrict__ part) {        // [15, 40, 32]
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

    constexpr int kPer = 20;
    const int base_id = i0 + tid;
    float rv[kPer];
    uint32_t alive = 0u;
    #pragma unroll
    for (int u = 0; u < kPer; ++u) {
        const int j = tid + 256 * u;
        if (j < n) {
            rv[u] = row[base_id + 256 * u];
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

    constexpr int kTotal = kDfChunks * kDfTopK; // 640
    constexpr int kPer = (kTotal + 31) / 32;    // 20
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
    int32_t anchor,
    const int32_t* __restrict__ cand,      // [15, 32]
    const float* __restrict__ g,           // [15, 256]
    const uint32_t* __restrict__ pred,     // [202048, 128] BF16 pairs
    const uint32_t* __restrict__ succ,     // [202048, 128] BF16 pairs
    int32_t* __restrict__ draft_ids) {     // [16]
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    __shared__ float s_sc[16];
    __shared__ int s_id[16];
    __shared__ int s_prev;

    if (threadIdx.x == 0) {
        s_prev = anchor;
        draft_ids[0] = anchor;
    }
    __syncthreads();

    for (int d = 0; d < 15; ++d) {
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
        }
        __syncthreads();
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
