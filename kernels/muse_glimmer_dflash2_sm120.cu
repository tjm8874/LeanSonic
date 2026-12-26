// LeanSonic — Muse-Glimmer 1.5 DFlash-2 Assistant Blackwell (`sm_120a`) Kernels (Clean-Room)
// Governed by `spec/LeanSonic/Proofs/MuseGlimmer.lean`:
//   - 5 layers, hidden_size=6656, intermediate_size=19968, 32 Q / 8 KV, head_dim=128
//   - All layers sliding_attention (window=2048, RoPE theta=500000), bidirectional on draft block
//   - target_layer_ids = [1, 13, 25, 37, 49], fc: W4A16_NVFP4 [6656, 33280]
//   - attention_conv / mlp_conv: base_kernel BF16 [2, 2, 6656], kernel_projection BF16 [1664, 6656]
//   - candidate_selector: hidden_projection BF16 [256, 6656], pred/succ codebooks BF16 [202048, 256]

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
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

static __device__ __forceinline__ void df_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void df_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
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
    float* __restrict__ draft_probs_opt) { // optional [n_draft] top-16 softmax prob (#1260)
    const int slot_i = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int anchor = (anchors_opt != nullptr) ? anchors_opt[slot_i] : anchor_single;
    const int32_t* cand = cand_base + static_cast<size_t>(slot_i * n_draft) * 32;
    const float* g = g_base + static_cast<size_t>(slot_i * n_draft) * kDfRank;
    int32_t* draft_ids = draft_ids_base + static_cast<size_t>(slot_i) * (n_draft + 1);

    __shared__ float s_sc[16];
    __shared__ int s_id[16];
    __shared__ int s_prev;

    if (threadIdx.x == 0) {
        s_prev = anchor;
        draft_ids[0] = anchor;
    }
    __syncthreads();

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
