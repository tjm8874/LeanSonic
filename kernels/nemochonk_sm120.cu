// LeanSonic — Mistral 5 / NemoChonk-Nano-95B-A7B-Preview Blackwell (`sm_120a`) Kernels (Clean-Room)
// Governed by `spec/LeanSonic/Proofs/NemoChonk.lean`:
//   - 40 hybrid mixer blocks (32 GDP `r=3` Householder + 8 DSA NoPE MQA `topk=2048`)
//   - 32 FFN sublayers (4 Dense + 28 Shortcut Latent MoE `512` experts, `top-10`, `routed_scale=3.16`)
//   - Wide Residual (`3` streams, `max_forget = 0.1`)
//   - Algebraic Half-Rate NVFP4 MoE (`E2M1` + 1 `UE4M3` / 32 elements + per-expert `scale2 = 2^(e_max - 135)`)
//   - Clamped Squared-ReLU: `relu(bf16(16 * tanh(x / 16)))^2`
//   - All `__global__` entrypoints prefixed `nc_` (`ChangeImpactAndNonInterference.lean`).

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
#include "include/common/argmax_rank_key.cuh"

namespace {

static constexpr int kNcDim             = leansonic::verified::kNcDim1501;
static constexpr int kNcVocab           = leansonic::verified::kNcVocab1501;
static constexpr int kNcGdpHeads        = leansonic::verified::kNcGdpHeads1501;
static constexpr int kNcGdpDk           = leansonic::verified::kNcGdpDk1501;
static constexpr int kNcGdpDv           = leansonic::verified::kNcGdpDv1501;
static constexpr int kNcGdpR            = leansonic::verified::kNcGdpR1501;
static constexpr int kNcGdpConvCh       = leansonic::verified::kNcGdpConvCh1501; // 3072 + 9216 + 4608
static constexpr int kNcGdpVDim         = leansonic::verified::kNcGdpVDim1501;  // 24 * 64
static constexpr int kNcGdpInRows       = leansonic::verified::kNcGdpInRows1501; // 16896 + 1536 + 72 + 24
static constexpr int kNcDsaHeads        = leansonic::verified::kNcDsaHeads1501;
static constexpr int kNcDsaHeadDim      = leansonic::verified::kNcDsaHeadDim1501;
static constexpr int kNcDsaIdxHeads     = leansonic::verified::kNcDsaIdxHeads1501;
static constexpr int kNcDsaIdxDim       = leansonic::verified::kNcDsaIdxDim1501;
static constexpr int kNcDsaTopK         = leansonic::verified::kNcDsaTopK1501;
static constexpr int kNcMoeExperts      = leansonic::verified::kNcMoeExperts1501;
static constexpr int kNcMoeTopK         = leansonic::verified::kNcMoeTopK1501;
static constexpr int kNcMoeLatentDim    = leansonic::verified::kNcMoeLatentDim1501;
static constexpr int kNcMoeHiddenDim    = leansonic::verified::kNcMoeHiddenDim1501;
static constexpr float kNcMoeScale      = leansonic::verified::kNcMoeScale1501;
static constexpr float kNcGdpQScale     = leansonic::verified::kNcGdpQScale1501; // 1 / sqrt(128)
static constexpr float kNcDsaAttnScale  = leansonic::verified::kNcDsaAttnScale1501; // 1 / sqrt(256)
static constexpr float kNcIdxWScale     = leansonic::verified::kNcIdxWScale1501; // 1 / sqrt(128 * 4)

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t b) {
    return __int_as_float(static_cast<int>(static_cast<uint32_t>(b) << 16));
}

__device__ __forceinline__ uint16_t nc_f32_to_bf16_rn(float x) {
    uint32_t u = static_cast<uint32_t>(__float_as_int(x));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float nc_f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#else
    return 0.0f;
#endif
}

__device__ __forceinline__ uint16_t nc_f32_to_f16_rn(float x) {
#if defined(__CUDA_ARCH__)
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t nc_hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return c;
#endif
}

__device__ __forceinline__ float nc_h2_sum_f32(uint32_t h2) {
    return nc_f16_to_f32(static_cast<uint16_t>(h2 & 0xFFFFu))
         + nc_f16_to_f32(static_cast<uint16_t>(h2 >> 16));
}

__device__ __forceinline__ float nc_ue4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h01;
    const uint16_t w2 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(w2));
    return nc_f16_to_f32(static_cast<uint16_t>(h01 & 0xFFFFu));
#else
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 512.0f);
    }
    const uint32_t f_bits = ((exp + 120u) << 23) | (man << 20);
    return __int_as_float(static_cast<int>(f_bits));
#endif
}

__device__ __forceinline__ uint32_t nc_e2m1x2_to_f16x2(uint32_t b) {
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

// Dot 16 packed E2M1 weights (uint2) against 16 FP16 activations (two uint4 = 8 half2).
__device__ __forceinline__ float nc_dot16_e2m1_h2_f32(uint2 wv, const uint4& x0, const uint4& x1) {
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
    acc = nc_hfma2_u32(h0, x0.x, acc);
    acc = nc_hfma2_u32(h1, x0.y, acc);
    acc = nc_hfma2_u32(h2, x0.z, acc);
    acc = nc_hfma2_u32(h3, x0.w, acc);
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(wv.y));
    acc = nc_hfma2_u32(h0, x1.x, acc);
    acc = nc_hfma2_u32(h1, x1.y, acc);
    acc = nc_hfma2_u32(h2, x1.z, acc);
    acc = nc_hfma2_u32(h3, x1.w, acc);
    return nc_h2_sum_f32(acc);
#else
    uint32_t acc = 0u;
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.x),       x0.x, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.x >> 8),  x0.y, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.x >> 16), x0.z, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.x >> 24), x0.w, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.y),       x1.x, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.y >> 8),  x1.y, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.y >> 16), x1.z, acc);
    acc = nc_hfma2_u32(nc_e2m1x2_to_f16x2(wv.y >> 24), x1.w, acc);
    return nc_h2_sum_f32(acc);
#endif
}

__device__ __forceinline__ float nc_dot8_bf16_f32(const uint4& wv, const uint4& xv) {
    float a = 0.0f;
    a = fmaf(__int_as_float(static_cast<int>(wv.x << 16)),       __int_as_float(static_cast<int>(xv.x << 16)),       a);
    a = fmaf(__int_as_float(static_cast<int>(wv.x & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a);
    a = fmaf(__int_as_float(static_cast<int>(wv.y << 16)),       __int_as_float(static_cast<int>(xv.y << 16)),       a);
    a = fmaf(__int_as_float(static_cast<int>(wv.y & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a);
    a = fmaf(__int_as_float(static_cast<int>(wv.z << 16)),       __int_as_float(static_cast<int>(xv.z << 16)),       a);
    a = fmaf(__int_as_float(static_cast<int>(wv.z & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a);
    a = fmaf(__int_as_float(static_cast<int>(wv.w << 16)),       __int_as_float(static_cast<int>(xv.w << 16)),       a);
    a = fmaf(__int_as_float(static_cast<int>(wv.w & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a);
    return a;
}

__device__ __forceinline__ float nc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nc_halfwarp_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float nc_fast_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float nc_fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float nc_fast_softplus(float x) {
    if (x > 20.0f) return x;
    float e = nc_fast_exp(x);
    float lg2;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg2) : "f"(1.0f + e));
    return lg2 * 0.6931471805599453f;
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + nc_fast_exp(-x));
}

__device__ __forceinline__ float nc_clamped_relu2_16(float x) {
    // relu(bf16(16 * tanh(f32(x) / 16)))^2
    if (x <= 0.0f) return 0.0f;
    float c = 16.0f * nc_fast_tanh(x * 0.0625f);
    c = nc_bf16_to_f32(nc_f32_to_bf16_rn(c));
    return c * c;
}

} // namespace

// ============================================================================
// 1. Embedding & Wide Residual (3 streams, max_forget = 0.1)
// ============================================================================

extern "C" __global__ void nc_embed_wide_init(
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    const uint32_t* __restrict__ d_tok_id, // nullable; if non-null reads token ID from device (CUDA Graph!)
    uint32_t tok_id_imm,                   // fallback immediate token ID
    float* __restrict__ streams            // [3, 3072] F32
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kNcDim) return;
    const uint64_t tid = static_cast<uint64_t>((d_tok_id != nullptr) ? d_tok_id[0] : tok_id_imm);
    const float v = nc_bf16_to_f32(tok_embd[tid * kNcDim + d]);
    streams[d]              = v;
    streams[d + kNcDim]     = v;
    streams[d + 2 * kNcDim] = v;
}

// Single Wide Residual read + RMSNorm -> BF16 (1 CTA of 256 threads per token row).
extern "C" __global__ void nc_wide_read_rmsnorm(
    const float* __restrict__ streams,   // [B, 3, 3072]
    float rw0, float rw1, float rw2,     // precomputed sigmoid(read_logit[0..2])
    const uint16_t* __restrict__ norm_w, // [3072] BF16
    uint16_t* __restrict__ out_bf16,     // [B, 3072] BF16
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x; // 0..255
    const float* s0 = streams + (b * 3 + 0) * kNcDim;
    const float* s1 = streams + (b * 3 + 1) * kNcDim;
    const float* s2 = streams + (b * 3 + 2) * kNcDim;

    float vals[12]; // 3072 / 256 = 12
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        const float v = rw0 * s0[d] + rw1 * s1[d] + rw2 * s2[d];
        vals[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = nc_warp_sum(sum_sq);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    float total = (lane < 8) ? smem[lane] : 0.0f;
    total = nc_warp_sum(total);
    const float inv = rsqrtf(total * (1.0f / static_cast<float>(kNcDim)) + eps);

    uint16_t* dst = out_bf16 + b * kNcDim;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        dst[d] = nc_f32_to_bf16_rn(vals[i] * inv * nc_bf16_to_f32(norm_w[d]));
    }
}

// Dual Wide Residual read + RMSNorm for Shortcut MoE blocks (reads streams ONCE!).
extern "C" __global__ void nc_wide_read_rmsnorm_dual(
    const float* __restrict__ streams,    // [B, 3, 3072]
    float rw0_a, float rw1_a, float rw2_a,
    const uint16_t* __restrict__ norm_wa, // [3072]
    uint16_t* __restrict__ out_a_bf16,    // [B, 3072]
    float rw0_b, float rw1_b, float rw2_b,
    const uint16_t* __restrict__ norm_wb, // [3072]
    uint16_t* __restrict__ out_b_bf16,    // [B, 3072]
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const float* s0 = streams + (b * 3 + 0) * kNcDim;
    const float* s1 = streams + (b * 3 + 1) * kNcDim;
    const float* s2 = streams + (b * 3 + 2) * kNcDim;

    float va[12], vb[12];
    float sq_a = 0.0f, sq_b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        const float x0 = s0[d], x1 = s1[d], x2 = s2[d];
        const float a = rw0_a * x0 + rw1_a * x1 + rw2_a * x2;
        const float bb = rw0_b * x0 + rw1_b * x1 + rw2_b * x2;
        va[i] = a;
        vb[i] = bb;
        sq_a = fmaf(a, a, sq_a);
        sq_b = fmaf(bb, bb, sq_b);
    }
    sq_a = nc_warp_sum(sq_a);
    sq_b = nc_warp_sum(sq_b);
    __shared__ float smem_a[8], smem_b[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_a[warp] = sq_a;
        smem_b[warp] = sq_b;
    }
    __syncthreads();
    float ta = (lane < 8) ? smem_a[lane] : 0.0f;
    float tb = (lane < 8) ? smem_b[lane] : 0.0f;
    ta = nc_warp_sum(ta);
    tb = nc_warp_sum(tb);
    const float inv_a = rsqrtf(ta * (1.0f / static_cast<float>(kNcDim)) + eps);
    const float inv_b = rsqrtf(tb * (1.0f / static_cast<float>(kNcDim)) + eps);

    uint16_t* da = out_a_bf16 + b * kNcDim;
    uint16_t* db = out_b_bf16 + b * kNcDim;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        da[d] = nc_f32_to_bf16_rn(va[i] * inv_a * nc_bf16_to_f32(norm_wa[d]));
        db[d] = nc_f32_to_bf16_rn(vb[i] * inv_b * nc_bf16_to_f32(norm_wb[d]));
    }
}

// Wide Residual write: streams[r, d] = ret[r] * streams[r, d] + ww[r] * update[d].
extern "C" __global__ void nc_wide_write_f32(
    float* __restrict__ streams,       // [B, 3, 3072]
    const float* __restrict__ update,  // [B, 3072]
    float ret0, float ret1, float ret2,
    float ww0, float ww1, float ww2,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kNcDim) return;
    const float u = update[b * kNcDim + d];
    const int base = b * 3 * kNcDim + d;
    streams[base]              = fmaf(ret0, streams[base],              ww0 * u);
    streams[base + kNcDim]     = fmaf(ret1, streams[base + kNcDim],     ww1 * u);
    streams[base + 2 * kNcDim] = fmaf(ret2, streams[base + 2 * kNcDim], ww2 * u);
}

// Fused Wide Residual write + next read + RMSNorm using vectorized `float4` 128-bit loads/stores!
// 256 threads x 3 float4 = 3072 elements -> 4x fewer memory transactions vs scalar.
extern "C" __global__ void nc_wide_write_and_read_rmsnorm(
    float* __restrict__ streams,          // [B, 3, 3072] updated in-place
    const float* __restrict__ update,     // [B, 3072]
    float ret0, float ret1, float ret2,
    float ww0, float ww1, float ww2,
    float rw0, float rw1, float rw2,
    const uint16_t* __restrict__ norm_w,  // [3072]
    uint16_t* __restrict__ out_bf16,      // [B, 3072]
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x; // 0..255
    float4* s0 = reinterpret_cast<float4*>(streams + (b * 3 + 0) * kNcDim);
    float4* s1 = reinterpret_cast<float4*>(streams + (b * 3 + 1) * kNcDim);
    float4* s2 = reinterpret_cast<float4*>(streams + (b * 3 + 2) * kNcDim);
    const float4* upd = reinterpret_cast<const float4*>(update + b * kNcDim);

    float4 vals[3];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid; // 0..767 (768 float4 = 3072 floats)
        const float4 u = upd[vidx];
        const float4 o0 = s0[vidx];
        const float4 o1 = s1[vidx];
        const float4 o2 = s2[vidx];
        const float4 n0 = make_float4(fmaf(ret0, o0.x, ww0 * u.x), fmaf(ret0, o0.y, ww0 * u.y),
                                      fmaf(ret0, o0.z, ww0 * u.z), fmaf(ret0, o0.w, ww0 * u.w));
        const float4 n1 = make_float4(fmaf(ret1, o1.x, ww1 * u.x), fmaf(ret1, o1.y, ww1 * u.y),
                                      fmaf(ret1, o1.z, ww1 * u.z), fmaf(ret1, o1.w, ww1 * u.w));
        const float4 n2 = make_float4(fmaf(ret2, o2.x, ww2 * u.x), fmaf(ret2, o2.y, ww2 * u.y),
                                      fmaf(ret2, o2.z, ww2 * u.z), fmaf(ret2, o2.w, ww2 * u.w));
        s0[vidx] = n0;
        s1[vidx] = n1;
        s2[vidx] = n2;
        const float4 v = make_float4(
            rw0 * n0.x + rw1 * n1.x + rw2 * n2.x,
            rw0 * n0.y + rw1 * n1.y + rw2 * n2.y,
            rw0 * n0.z + rw1 * n1.z + rw2 * n2.z,
            rw0 * n0.w + rw1 * n1.w + rw2 * n2.w);
        vals[i] = v;
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    sum_sq = nc_warp_sum(sum_sq);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    float total = (lane < 8) ? smem[lane] : 0.0f;
    total = nc_warp_sum(total);
    const float inv = rsqrtf(total * (1.0f / static_cast<float>(kNcDim)) + eps);

    const uint2* nw_v = reinterpret_cast<const uint2*>(norm_w);
    uint2* dst_v = reinterpret_cast<uint2*>(out_bf16 + b * kNcDim);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid;
        const uint2 nw = nw_v[vidx];
        const float4 v = vals[i];
        const uint16_t b0 = nc_f32_to_bf16_rn(v.x * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.x & 0xFFFFu)));
        const uint16_t b1 = nc_f32_to_bf16_rn(v.y * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.x >> 16)));
        const uint16_t b2 = nc_f32_to_bf16_rn(v.z * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.y & 0xFFFFu)));
        const uint16_t b3 = nc_f32_to_bf16_rn(v.w * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.y >> 16)));
        dst_v[vidx] = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                 static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

// Fused Wide Residual write + next DUAL read + RMSNorm (vectorized `float4` 128-bit loads/stores).
extern "C" __global__ void nc_wide_write_and_read_rmsnorm_dual(
    float* __restrict__ streams,          // [B, 3, 3072] updated in-place
    const float* __restrict__ update,     // [B, 3072]
    float ret0, float ret1, float ret2,
    float ww0, float ww1, float ww2,
    float rw0_a, float rw1_a, float rw2_a,
    const uint16_t* __restrict__ norm_wa,
    uint16_t* __restrict__ out_a_bf16,
    float rw0_b, float rw1_b, float rw2_b,
    const uint16_t* __restrict__ norm_wb,
    uint16_t* __restrict__ out_b_bf16,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    float4* s0 = reinterpret_cast<float4*>(streams + (b * 3 + 0) * kNcDim);
    float4* s1 = reinterpret_cast<float4*>(streams + (b * 3 + 1) * kNcDim);
    float4* s2 = reinterpret_cast<float4*>(streams + (b * 3 + 2) * kNcDim);
    const float4* upd = reinterpret_cast<const float4*>(update + b * kNcDim);

    float4 va[3], vb[3];
    float sq_a = 0.0f, sq_b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid;
        const float4 u = upd[vidx];
        const float4 o0 = s0[vidx];
        const float4 o1 = s1[vidx];
        const float4 o2 = s2[vidx];
        const float4 n0 = make_float4(fmaf(ret0, o0.x, ww0 * u.x), fmaf(ret0, o0.y, ww0 * u.y),
                                      fmaf(ret0, o0.z, ww0 * u.z), fmaf(ret0, o0.w, ww0 * u.w));
        const float4 n1 = make_float4(fmaf(ret1, o1.x, ww1 * u.x), fmaf(ret1, o1.y, ww1 * u.y),
                                      fmaf(ret1, o1.z, ww1 * u.z), fmaf(ret1, o1.w, ww1 * u.w));
        const float4 n2 = make_float4(fmaf(ret2, o2.x, ww2 * u.x), fmaf(ret2, o2.y, ww2 * u.y),
                                      fmaf(ret2, o2.z, ww2 * u.z), fmaf(ret2, o2.w, ww2 * u.w));
        s0[vidx] = n0;
        s1[vidx] = n1;
        s2[vidx] = n2;
        const float4 a = make_float4(
            rw0_a * n0.x + rw1_a * n1.x + rw2_a * n2.x,
            rw0_a * n0.y + rw1_a * n1.y + rw2_a * n2.y,
            rw0_a * n0.z + rw1_a * n1.z + rw2_a * n2.z,
            rw0_a * n0.w + rw1_a * n1.w + rw2_a * n2.w);
        const float4 bb = make_float4(
            rw0_b * n0.x + rw1_b * n1.x + rw2_b * n2.x,
            rw0_b * n0.y + rw1_b * n1.y + rw2_b * n2.y,
            rw0_b * n0.z + rw1_b * n1.z + rw2_b * n2.z,
            rw0_b * n0.w + rw1_b * n1.w + rw2_b * n2.w);
        va[i] = a;
        vb[i] = bb;
        sq_a = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq_a))));
        sq_b = fmaf(bb.x, bb.x, fmaf(bb.y, bb.y, fmaf(bb.z, bb.z, fmaf(bb.w, bb.w, sq_b))));
    }
    sq_a = nc_warp_sum(sq_a);
    sq_b = nc_warp_sum(sq_b);
    __shared__ float smem_a[8], smem_b[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        smem_a[warp] = sq_a;
        smem_b[warp] = sq_b;
    }
    __syncthreads();
    float ta = (lane < 8) ? smem_a[lane] : 0.0f;
    float tb = (lane < 8) ? smem_b[lane] : 0.0f;
    ta = nc_warp_sum(ta);
    tb = nc_warp_sum(tb);
    const float inv_a = rsqrtf(ta * (1.0f / static_cast<float>(kNcDim)) + eps);
    const float inv_b = rsqrtf(tb * (1.0f / static_cast<float>(kNcDim)) + eps);

    const uint2* nwa_v = reinterpret_cast<const uint2*>(norm_wa);
    const uint2* nwb_v = reinterpret_cast<const uint2*>(norm_wb);
    uint2* da_v = reinterpret_cast<uint2*>(out_a_bf16 + b * kNcDim);
    uint2* db_v = reinterpret_cast<uint2*>(out_b_bf16 + b * kNcDim);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid;
        const uint2 nwa = nwa_v[vidx];
        const uint2 nwb = nwb_v[vidx];
        const float4 a = va[i];
        const float4 bb = vb[i];
        const uint16_t a0 = nc_f32_to_bf16_rn(a.x * inv_a * nc_bf16_to_f32(static_cast<uint16_t>(nwa.x & 0xFFFFu)));
        const uint16_t a1 = nc_f32_to_bf16_rn(a.y * inv_a * nc_bf16_to_f32(static_cast<uint16_t>(nwa.x >> 16)));
        const uint16_t a2 = nc_f32_to_bf16_rn(a.z * inv_a * nc_bf16_to_f32(static_cast<uint16_t>(nwa.y & 0xFFFFu)));
        const uint16_t a3 = nc_f32_to_bf16_rn(a.w * inv_a * nc_bf16_to_f32(static_cast<uint16_t>(nwa.y >> 16)));
        da_v[vidx] = make_uint2(static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
                                static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16));
        const uint16_t b0 = nc_f32_to_bf16_rn(bb.x * inv_b * nc_bf16_to_f32(static_cast<uint16_t>(nwb.x & 0xFFFFu)));
        const uint16_t b1 = nc_f32_to_bf16_rn(bb.y * inv_b * nc_bf16_to_f32(static_cast<uint16_t>(nwb.x >> 16)));
        const uint16_t b2 = nc_f32_to_bf16_rn(bb.z * inv_b * nc_bf16_to_f32(static_cast<uint16_t>(nwb.y & 0xFFFFu)));
        const uint16_t b3 = nc_f32_to_bf16_rn(bb.w * inv_b * nc_bf16_to_f32(static_cast<uint16_t>(nwb.y >> 16)));
        db_v[vidx] = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

// ============================================================================
// 2. High-Throughput Vectorized BF16 GEMV (128-bit uint4 loads, 8 warps/CTA)
// ============================================================================
// Flags:
//   mode = 0: write raw F32 to out_f32
//   mode = 1: add raw F32 to out_f32 (out_f32 += dot)
//   mode = 2: write BF16 to out_bf16
//   mode = 3: apply clamped_relu2_16 and write BF16 to out_bf16

extern "C" __global__ void nc_bf16_gemv(
    const uint16_t* __restrict__ W,   // [M, K] BF16 (K % 256 == 0)
    const uint16_t* __restrict__ X,   // [B, K] BF16
    void* __restrict__ out,           // [B, M] F32 or BF16
    int M, int K, int B, int mode
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int warps_per_cta = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_cta + warp;
    if (row >= M) return;

    const int k_vec = K >> 3; // number of uint4 (8 BF16 each)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(row) * K);
    const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(b) * K);

    float acc = 0.0f;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 wv = w_row[kv];
        const uint4 xv = x_row[kv];
        acc = fmaf(__int_as_float(static_cast<int>(wv.x << 16)),         __int_as_float(static_cast<int>(xv.x << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.x & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.y << 16)),         __int_as_float(static_cast<int>(xv.y << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.y & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.z << 16)),         __int_as_float(static_cast<int>(xv.z << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.z & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.w << 16)),         __int_as_float(static_cast<int>(xv.w << 16)),         acc);
        acc = fmaf(__int_as_float(static_cast<int>(wv.w & 0xFFFF0000u)), __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), acc);
    }
    acc = nc_warp_sum(acc);

    if (lane == 0) {
        const uint64_t idx = static_cast<uint64_t>(b) * M + row;
        if (mode == 0) {
            reinterpret_cast<float*>(out)[idx] = acc;
        } else if (mode == 1) {
            reinterpret_cast<float*>(out)[idx] += acc;
        } else if (mode == 2) {
            reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(acc);
        } else {
            reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(acc));
        }
    }
}

// 2-Row Register-Sharing Vectorized BF16 GEMV (`B = 1` decode, `M % 16 == 0`, `K % 256 == 0`).
// Loads `X` ONCE per warp for 2 adjacent rows -> 2x less X traffic/unpacking + 2x weight MLP!
extern "C" __global__ void nc_bf16_gemv_2r(
    const uint16_t* __restrict__ W, // [M, K] BF16
    const uint16_t* __restrict__ X, // [K] BF16
    void* __restrict__ out,         // [M] F32 or BF16
    int M, int K, int mode
) {
    const int warp = threadIdx.x >> 5; // 0..7 (8 warps = 16 output rows/CTA)
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= M) return;

    const int k_vec = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(row0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(row0 + 1) * K);
    const uint4* xr = reinterpret_cast<const uint4*>(X);

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 xv = xr[kv];
        const uint4 wv0 = w0[kv];
        const uint4 wv1 = w1[kv];
        const float x0 = __int_as_float(static_cast<int>(xv.x << 16));
        const float x1 = __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u));
        const float x2 = __int_as_float(static_cast<int>(xv.y << 16));
        const float x3 = __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u));
        const float x4 = __int_as_float(static_cast<int>(xv.z << 16));
        const float x5 = __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u));
        const float x6 = __int_as_float(static_cast<int>(xv.w << 16));
        const float x7 = __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u));

        a0 = fmaf(__int_as_float(static_cast<int>(wv0.x << 16)),       x0, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.x & 0xFFFF0000u)), x1, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.y << 16)),       x2, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.y & 0xFFFF0000u)), x3, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.z << 16)),       x4, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.z & 0xFFFF0000u)), x5, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.w << 16)),       x6, a0);
        a0 = fmaf(__int_as_float(static_cast<int>(wv0.w & 0xFFFF0000u)), x7, a0);

        a1 = fmaf(__int_as_float(static_cast<int>(wv1.x << 16)),       x0, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.x & 0xFFFF0000u)), x1, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.y << 16)),       x2, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.y & 0xFFFF0000u)), x3, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.z << 16)),       x4, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.z & 0xFFFF0000u)), x5, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.w << 16)),       x6, a1);
        a1 = fmaf(__int_as_float(static_cast<int>(wv1.w & 0xFFFF0000u)), x7, a1);
    }
    a0 = nc_warp_sum(a0);
    a1 = nc_warp_sum(a1);
    if (lane == 0) {
        if (mode == 0) {
            float* o = reinterpret_cast<float*>(out);
            o[row0]     = a0;
            o[row0 + 1] = a1;
        } else if (mode == 1) {
            float* o = reinterpret_cast<float*>(out);
            o[row0]     += a0;
            o[row0 + 1] += a1;
        } else if (mode == 2) {
            uint16_t* o = reinterpret_cast<uint16_t*>(out);
            o[row0]     = nc_f32_to_bf16_rn(a0);
            o[row0 + 1] = nc_f32_to_bf16_rn(a1);
        } else {
            uint16_t* o = reinterpret_cast<uint16_t*>(out);
            o[row0]     = nc_f32_to_bf16_rn(nc_clamped_relu2_16(a0));
            o[row0 + 1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(a1));
        }
    }
}

// ============================================================================
// 3. GDP (Gated Delta Product, r = 3 Householder updates per token)
// ============================================================================

// Depthwise causal conv1d (k = 4) + SiLU on 16,896 QKV channels (updates conv_state in-place).
extern "C" __global__ void nc_gdp_conv_silu_step(
    const float* __restrict__ raw_qkv,    // [16896] F32 (rows 0..16896 of fused GDP input proj)
    const uint16_t* __restrict__ conv_w,  // [16896, 4] BF16 (w[0]=t-3, w[1]=t-2, w[2]=t-1, w[3]=t)
    float* __restrict__ conv_state,       // [16896, 3] F32 (s[0]=t-3, s[1]=t-2, s[2]=t-1)
    float* __restrict__ conv_out          // [16896] F32 (post-SiLU)
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kNcGdpConvCh) return;
    float* st = conv_state + c * 3;
    const uint16_t* cw = conv_w + c * 4;
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float cur = raw_qkv[c];

    float y = nc_bf16_to_f32(cw[0]) * s0;
    y = fmaf(nc_bf16_to_f32(cw[1]), s1, y);
    y = fmaf(nc_bf16_to_f32(cw[2]), s2, y);
    y = fmaf(nc_bf16_to_f32(cw[3]), cur, y);

    st[0] = s1;
    st[1] = s2;
    st[2] = cur;
    conv_out[c] = nc_silu(y);
}

// Fused 3x Householder Delta-Rule update + L2-norm + query readout + SiLU(gate) + per-head RMSNorm.
// Grid: 24 CTAs (1 per head), Block: 512 threads (16 warps = 4 v_rows per warp, 4 k-elems per lane).
extern "C" __global__ void nc_gdp_householder3_step(
    const float* __restrict__ conv_out,   // [16896] F32: q[24,128], k[3,24,128], v[3,24,64]
    const float* __restrict__ gate_raw,   // [1536] F32 (rows 16896..18432 of fused GDP input proj)
    const float* __restrict__ beta_raw,   // [72] F32   (rows 18432..18504, [3, 24])
    const float* __restrict__ decay_raw,  // [24] F32   (rows 18504..18528)
    const float* __restrict__ neg_exp_a,  // [24] F32   (precomputed -exp(A_log))
    const float* __restrict__ dt_bias,    // [24] F32
    const uint16_t* __restrict__ o_norm_w,// [1536] BF16
    float* __restrict__ state,            // [24, 64, 128] F32 (in-place update)
    uint16_t* __restrict__ out_bf16,      // [1536] BF16 (ready for wo BF16 GEMV)
    float eps_rms
) {
    const int h = blockIdx.x; // 0..23
    if (h >= kNcGdpHeads) return;
    const int tid = threadIdx.x;  // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    // Shared memory for L2-normalized q [128] and k[3][128], plus gated output [64] for RMSNorm.
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_out[64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    // Warps 0..3 collaboratively L2-normalize q (warp 0) and k[0..2] (warps 1..3).
    if (warp < 4) {
        const float* src = (warp == 0)
            ? (conv_out + h * kNcGdpDk)
            : (conv_out + 3072 + ((warp - 1) * kNcGdpHeads + h) * kNcGdpDk);
        float v0 = src[lane];
        float v1 = src[lane + 32];
        float v2 = src[lane + 64];
        float v3 = src[lane + 96];
        float nsq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        nsq = nc_warp_sum(nsq);
        const float inv = rsqrtf(nsq + 1.0e-6f);
        float* dst = (warp == 0) ? s_q : s_k[warp - 1];
        dst[lane]      = v0 * inv;
        dst[lane + 32] = v1 * inv;
        dst[lane + 64] = v2 * inv;
        dst[lane + 96] = v3 * inv;
    } else if (warp == 4 && lane < 3) {
        s_beta[lane] = 1.0f / (1.0f + nc_fast_exp(-beta_raw[lane * kNcGdpHeads + h]));
    } else if (warp == 5 && lane == 0) {
        const float x = decay_raw[h] + dt_bias[h];
        const float sp = nc_fast_softplus(x);
        s_decay = nc_fast_exp(neg_exp_a[h] * sp);
    }
    __syncthreads();

    const float q0 = s_q[lane],      q1 = s_q[lane + 32],      q2 = s_q[lane + 64],      q3 = s_q[lane + 96];
    const float k0_0 = s_k[0][lane], k0_1 = s_k[0][lane + 32], k0_2 = s_k[0][lane + 64], k0_3 = s_k[0][lane + 96];
    const float k1_0 = s_k[1][lane], k1_1 = s_k[1][lane + 32], k1_2 = s_k[1][lane + 64], k1_3 = s_k[1][lane + 96];
    const float k2_0 = s_k[2][lane], k2_1 = s_k[2][lane + 32], k2_2 = s_k[2][lane + 64], k2_3 = s_k[2][lane + 96];
    const float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
    const float dec = s_decay;

    const float* v_base = conv_out + 3072 + 9216;
    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;

    // Each of the 16 warps handles 4 v_rows (16 * 4 = 64 = kNcGdpDv).
    #pragma unroll
    for (int r_local = 0; r_local < 4; ++r_local) {
        const int v_row = warp * 4 + r_local;
        float* S_row = S_head + v_row * kNcGdpDk;

        // Load 4 k-elements per lane -> 128 elements total per warp, apply decay immediately.
        float s0 = S_row[lane]      * dec;
        float s1 = S_row[lane + 32] * dec;
        float s2 = S_row[lane + 64] * dec;
        float s3 = S_row[lane + 96] * dec;

        // Householder update u = 0 (with decay already applied)
        {
            const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
            const float v0 = v_base[(0 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta0 * (v0 - pred);
            s0 = fmaf(d, k0_0, s0);
            s1 = fmaf(d, k0_1, s1);
            s2 = fmaf(d, k0_2, s2);
            s3 = fmaf(d, k0_3, s3);
        }
        // Householder update u = 1 (no decay)
        {
            const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
            const float v1 = v_base[(1 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta1 * (v1 - pred);
            s0 = fmaf(d, k1_0, s0);
            s1 = fmaf(d, k1_1, s1);
            s2 = fmaf(d, k1_2, s2);
            s3 = fmaf(d, k1_3, s3);
        }
        // Householder update u = 2 (no decay)
        {
            const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
            const float v2 = v_base[(2 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta2 * (v2 - pred);
            s0 = fmaf(d, k2_0, s0);
            s1 = fmaf(d, k2_1, s1);
            s2 = fmaf(d, k2_2, s2);
            s3 = fmaf(d, k2_3, s3);
        }

        // Write updated state back to DRAM ONCE
        S_row[lane]      = s0;
        S_row[lane + 32] = s1;
        S_row[lane + 64] = s2;
        S_row[lane + 96] = s3;

        // Readout after 3rd update: out = (1 / sqrt(128)) * (S @ q_norm) * silu(gate)
        const float o = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * kNcGdpQScale;
        if (lane == 0) {
            const float g = gate_raw[h * kNcGdpDv + v_row];
            s_out[v_row] = o * nc_silu(g);
        }
    }
    __syncthreads();

    // Per-head RMSNorm over 64 v-dims (warps 0 and 1 handle lanes 0..63).
    // Note: `__syncthreads()` MUST be reached by ALL 512 threads!
    __shared__ float s_rms[2];
    float val = 0.0f;
    if (tid < 64) {
        val = s_out[tid];
        const float sq_w = nc_warp_sum(val * val);
        if (lane == 0) s_rms[warp] = sq_w;
    }
    __syncthreads();
    if (tid < 64) {
        const float inv = rsqrtf((s_rms[0] + s_rms[1]) * (1.0f / 64.0f) + eps_rms);
        const int idx = h * kNcGdpDv + tid;
        out_bf16[idx] = nc_f32_to_bf16_rn(val * inv * nc_bf16_to_f32(o_norm_w[idx]));
    }
}

// ============================================================================
// 4. DSA NoPE MQA (`n_heads=16, n_kv_heads=1, head_dim=256`, `topk=2048`)
// ============================================================================

// Store K, V at `pos` into BF16 KV cache (`[max_ctx, 256]`) and compute LayerNorm'd indexer K (`[max_ctx, 128]`).
extern "C" __global__ void nc_dsa_kv_and_idx_k_store(
    const float* __restrict__ qkv_raw,    // [4608] F32: Q[4096], K[256], V[256]
    const float* __restrict__ idx_k_raw,  // [128] F32 (wk_idx @ x)
    const uint16_t* __restrict__ kn_w,    // [128] BF16
    const uint16_t* __restrict__ kn_b,    // [128] BF16
    uint16_t* __restrict__ k_cache,       // [max_ctx, 256] BF16
    uint16_t* __restrict__ v_cache,       // [max_ctx, 256] BF16
    uint16_t* __restrict__ idx_k_cache,   // [max_ctx, 128] BF16
    const int* __restrict__ d_pos,        // nullable; if non-null reads pos from device (CUDA Graph!)
    int pos_imm
) {
    // 1 CTA of 256 threads
    const int pos = (d_pos != nullptr) ? d_pos[0] : pos_imm;
    const int tid = threadIdx.x;
    k_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv_raw[4096 + tid]);
    v_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv_raw[4096 + 256 + tid]);

    // LayerNorm (eps = 1e-6) on idx_k_raw[0..127] using threads 0..127.
    // Note: ALL 256 threads MUST reach every `__syncthreads()`!
    __shared__ float s_sum[4], s_sq[4];
    float v = (tid < 128) ? idx_k_raw[tid] : 0.0f;
    if (tid < 128) {
        float wsum = nc_warp_sum(v);
        if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    }
    __syncthreads();
    float diff = 0.0f;
    if (tid < 128) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        diff = v - mean;
        float wsq = nc_warp_sum(diff * diff);
        if ((tid & 31) == 0) s_sq[tid >> 5] = wsq;
    }
    __syncthreads();
    if (tid < 128) {
        const float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float inv = rsqrtf(var + 1.0e-6f);
        const float out = diff * inv * nc_bf16_to_f32(kn_w[tid]) + nc_bf16_to_f32(kn_b[tid]);
        idx_k_cache[static_cast<size_t>(pos) * 128 + tid] = nc_f32_to_bf16_rn(out);
    }
}

// LayerNorm BF16 [3072] -> BF16 [3072] (for DSA indexer q_input_norm when seq_len > 2048).
extern "C" __global__ void nc_layernorm_3072(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ b_bf16,
    uint16_t* __restrict__ out_bf16,
    float eps
) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float vals[12];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float v = nc_bf16_to_f32(x_bf16[i * 256 + tid]);
        vals[i] = v;
        sum += v;
    }
    sum = nc_warp_sum(sum);
    // Issue #1482 (TensorFold#11778 self-audit): separate sm_sum / sm_sq banks eliminate
    // cross-warp WAR data races with 0 extra __syncthreads() and 0-ULP identical arithmetic.
    __shared__ float sm_sum[8];
    __shared__ float sm_sq[8];
    if (lane == 0) sm_sum[warp] = sum;
    __syncthreads();
    float tot = (lane < 8) ? sm_sum[lane] : 0.0f;
    const float mean = nc_warp_sum(tot) * (1.0f / 3072.0f);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float d = vals[i] - mean;
        vals[i] = d;
        sq = fmaf(d, d, sq);
    }
    sq = nc_warp_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    float tot_sq = (lane < 8) ? sm_sq[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot_sq) * (1.0f / 3072.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = i * 256 + tid;
        const float y = vals[i] * inv * nc_bf16_to_f32(w_bf16[idx]) + nc_bf16_to_f32(b_bf16[idx]);
        out_bf16[idx] = nc_f32_to_bf16_rn(y);
    }
}

// Lightning Indexer score computation for seq_len > 2048:
// scores[t] = sum_{h=0..3} (w[h] / sqrt(512)) * relu(q[h] . k_idx[t])
extern "C" __global__ void nc_dsa_indexer_scores(
    const float* __restrict__ q_idx,      // [4, 128] F32
    const float* __restrict__ w_idx,      // [4] F32
    const uint16_t* __restrict__ idx_k,   // [max_ctx, 128] BF16
    float* __restrict__ scores,           // [seq_len] F32
    int seq_len
) {
    // 8 warps/CTA, 1 warp per KV position t
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= seq_len) return;
    const uint16_t* kp = idx_k + static_cast<size_t>(t) * 128;
    const float k0 = nc_bf16_to_f32(kp[lane]);
    const float k1 = nc_bf16_to_f32(kp[lane + 32]);
    const float k2 = nc_bf16_to_f32(kp[lane + 64]);
    const float k3 = nc_bf16_to_f32(kp[lane + 96]);
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qp = q_idx + h * 128;
        float dot = q_idx[h * 128 + lane] * k0
                  + qp[lane + 32] * k1
                  + qp[lane + 64] * k2
                  + qp[lane + 96] * k3;
        dot = nc_warp_sum(dot);
        if (dot > 0.0f) {
            total += (w_idx[h] * kNcIdxWScale) * dot;
        }
    }
    if (lane == 0) scores[t] = total;
}

// Split-KV Vectorized (uint4 128-bit) MQA decode attention: 16 heads, 1 KV head, head_dim = 256, NoPE.
// Grid: (16, n_splits), Block: 256 threads (8 warps).
// When n_splits == 1, writes directly to out_bf16. When n_splits > 1, writes partial (m, l, o[256]) to split_buf.
// Uses uint4 128-bit vectorized K/V loads (32 lanes x 8 BF16 = 256 dims in ONE 128-bit load per lane!).
extern "C" __global__ void nc_dsa_mqa_decode_split(
    const float* __restrict__ q_raw,      // [16, 256] F32
    const uint16_t* __restrict__ k_cache, // [max_ctx, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_ctx, 256] BF16
    const int* __restrict__ topk_idx,     // nullable
    uint16_t* __restrict__ out_bf16,      // [16, 256] BF16 (used when n_splits == 1)
    float* __restrict__ split_o,          // [n_splits, 16, 256] F32 (used when n_splits > 1)
    float* __restrict__ split_ml,         // [n_splits, 16, 2] F32 (m, l)
    const int* __restrict__ d_pos,        // nullable; CUDA Graph device pos
    int n_attend_imm,
    int n_splits
) {
    const int n_attend = (topk_idx == nullptr && d_pos != nullptr) ? (d_pos[0] + 1 + n_attend_imm) : n_attend_imm;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    if (h >= kNcDsaHeads || sp >= n_splits) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    // Contiguous 8 dims per lane (`lane * 8 .. lane * 8 + 7`) -> 1 single coalesced uint4 load for K and V!
    const float* qh = q_raw + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = t_start + warp; idx < t_end; idx += 8) {
        const int pos = (topk_idx != nullptr) ? topk_idx[idx] : idx;
        const uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos) * 256)[lane];

        float dot = 0.0f;
        dot = fmaf(qv[0], __int_as_float(static_cast<int>(kv.x << 16)),         dot);
        dot = fmaf(qv[1], __int_as_float(static_cast<int>(kv.x & 0xFFFF0000u)), dot);
        dot = fmaf(qv[2], __int_as_float(static_cast<int>(kv.y << 16)),         dot);
        dot = fmaf(qv[3], __int_as_float(static_cast<int>(kv.y & 0xFFFF0000u)), dot);
        dot = fmaf(qv[4], __int_as_float(static_cast<int>(kv.z << 16)),         dot);
        dot = fmaf(qv[5], __int_as_float(static_cast<int>(kv.z & 0xFFFF0000u)), dot);
        dot = fmaf(qv[6], __int_as_float(static_cast<int>(kv.w << 16)),         dot);
        dot = fmaf(qv[7], __int_as_float(static_cast<int>(kv.w & 0xFFFF0000u)), dot);
        dot = nc_warp_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = nc_fast_exp(m_w - m_new);
        const float p = nc_fast_exp(dot - m_new);
        l_w = l_w * alpha + p;
        acc[0] = fmaf(p, __int_as_float(static_cast<int>(vv.x << 16)),         acc[0] * alpha);
        acc[1] = fmaf(p, __int_as_float(static_cast<int>(vv.x & 0xFFFF0000u)), acc[1] * alpha);
        acc[2] = fmaf(p, __int_as_float(static_cast<int>(vv.y << 16)),         acc[2] * alpha);
        acc[3] = fmaf(p, __int_as_float(static_cast<int>(vv.y & 0xFFFF0000u)), acc[3] * alpha);
        acc[4] = fmaf(p, __int_as_float(static_cast<int>(vv.z << 16)),         acc[4] * alpha);
        acc[5] = fmaf(p, __int_as_float(static_cast<int>(vv.z & 0xFFFF0000u)), acc[5] * alpha);
        acc[6] = fmaf(p, __int_as_float(static_cast<int>(vv.w << 16)),         acc[6] * alpha);
        acc[7] = fmaf(p, __int_as_float(static_cast<int>(vv.w & 0xFFFF0000u)), acc[7] * alpha);
        m_w = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[warp][lane * 8 + j] = acc[j];
    }
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    if (n_splits == 1) {
        out_bf16[h * 256 + d] = nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    } else {
        split_o[(sp * kNcDsaHeads + h) * 256 + d] = o_tot;
        if (d == 0) {
            split_ml[(sp * kNcDsaHeads + h) * 2 + 0] = m_tot;
            split_ml[(sp * kNcDsaHeads + h) * 2 + 1] = l_tot;
        }
    }
}

__device__ __forceinline__ void nc_dsa_mqa_bf16_accum_step(
    const float qv[8],
    uint4 kv,
    uint4 vv,
    float& m_w,
    float& l_w,
    float acc[8]
) {
    float dot = 0.0f;
    dot = fmaf(qv[0], __int_as_float(static_cast<int>(kv.x << 16)),         dot);
    dot = fmaf(qv[1], __int_as_float(static_cast<int>(kv.x & 0xFFFF0000u)), dot);
    dot = fmaf(qv[2], __int_as_float(static_cast<int>(kv.y << 16)),         dot);
    dot = fmaf(qv[3], __int_as_float(static_cast<int>(kv.y & 0xFFFF0000u)), dot);
    dot = fmaf(qv[4], __int_as_float(static_cast<int>(kv.z << 16)),         dot);
    dot = fmaf(qv[5], __int_as_float(static_cast<int>(kv.z & 0xFFFF0000u)), dot);
    dot = fmaf(qv[6], __int_as_float(static_cast<int>(kv.w << 16)),         dot);
    dot = fmaf(qv[7], __int_as_float(static_cast<int>(kv.w & 0xFFFF0000u)), dot);
    dot = nc_warp_sum(dot);

    const float m_new = fmaxf(m_w, dot);
    const float alpha = nc_fast_exp(m_w - m_new);
    const float p = nc_fast_exp(dot - m_new);
    l_w = l_w * alpha + p;
    acc[0] = fmaf(p, __int_as_float(static_cast<int>(vv.x << 16)),         acc[0] * alpha);
    acc[1] = fmaf(p, __int_as_float(static_cast<int>(vv.x & 0xFFFF0000u)), acc[1] * alpha);
    acc[2] = fmaf(p, __int_as_float(static_cast<int>(vv.y << 16)),         acc[2] * alpha);
    acc[3] = fmaf(p, __int_as_float(static_cast<int>(vv.y & 0xFFFF0000u)), acc[3] * alpha);
    acc[4] = fmaf(p, __int_as_float(static_cast<int>(vv.z << 16)),         acc[4] * alpha);
    acc[5] = fmaf(p, __int_as_float(static_cast<int>(vv.z & 0xFFFF0000u)), acc[5] * alpha);
    acc[6] = fmaf(p, __int_as_float(static_cast<int>(vv.w << 16)),         acc[6] * alpha);
    acc[7] = fmaf(p, __int_as_float(static_cast<int>(vv.w & 0xFFFF0000u)), acc[7] * alpha);
    m_w = m_new;
}

// Issue #1331: 4-step KV-prefetch unrolled Split-KV BF16 MQA Decode (`0-ULP` bit-exact with 1-step).
extern "C" __global__ void nc_dsa_mqa_decode_split_u4(
    const float* __restrict__ q_raw,      // [16, 256] F32
    const uint16_t* __restrict__ k_cache, // [max_ctx, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_ctx, 256] BF16
    const int* __restrict__ topk_idx,     // nullable
    uint16_t* __restrict__ out_bf16,      // [16, 256] BF16 (used when n_splits == 1)
    float* __restrict__ split_o,          // [n_splits, 16, 256] F32 (used when n_splits > 1)
    float* __restrict__ split_ml,         // [n_splits, 16, 2] F32 (m, l)
    const int* __restrict__ d_pos,        // nullable; CUDA Graph device pos
    int n_attend_imm,
    int n_splits
) {
    const int n_attend = (topk_idx == nullptr && d_pos != nullptr) ? (d_pos[0] + 1 + n_attend_imm) : n_attend_imm;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    if (h >= kNcDsaHeads || sp >= n_splits) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qh = q_raw + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int idx = t_start + warp;
    for (; idx + 24 < t_end; idx += 32) {
        const int pos0 = (topk_idx != nullptr) ? topk_idx[idx]      : idx;
        const int pos1 = (topk_idx != nullptr) ? topk_idx[idx + 8]  : (idx + 8);
        const int pos2 = (topk_idx != nullptr) ? topk_idx[idx + 16] : (idx + 16);
        const int pos3 = (topk_idx != nullptr) ? topk_idx[idx + 24] : (idx + 24);

        const uint4 kv0 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint4 vv0 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint4 kv1 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint4 vv1 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint4 kv2 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint4 vv2 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint4 kv3 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos3) * 256)[lane];
        const uint4 vv3 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos3) * 256)[lane];

        nc_dsa_mqa_bf16_accum_step(qv, kv0, vv0, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv1, vv1, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv2, vv2, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv3, vv3, m_w, l_w, acc);
    }
    for (; idx < t_end; idx += 8) {
        const int pos = (topk_idx != nullptr) ? topk_idx[idx] : idx;
        const uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        nc_dsa_mqa_bf16_accum_step(qv, kv, vv, m_w, l_w, acc);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[warp][lane * 8 + j] = acc[j];
    }
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    if (n_splits == 1) {
        out_bf16[h * 256 + d] = nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    } else {
        split_o[(sp * kNcDsaHeads + h) * 256 + d] = o_tot;
        if (d == 0) {
            split_ml[(sp * kNcDsaHeads + h) * 2 + 0] = m_tot;
            split_ml[(sp * kNcDsaHeads + h) * 2 + 1] = l_tot;
        }
    }
}

// Merge `n_splits` Split-KV partials -> out_bf16 [16, 256] (`grid = 16`, `block = 256`).
extern "C" __global__ void nc_dsa_mqa_split_merge(
    const float* __restrict__ split_o,  // [n_splits, 16, 256]
    const float* __restrict__ split_ml, // [n_splits, 16, 2]
    uint16_t* __restrict__ out_bf16,    // [16, 256]
    int n_splits
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= kNcDsaHeads) return;
    float m_tot = -1.0e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float l = split_ml[(sp * kNcDsaHeads + h) * 2 + 1];
        if (l > 0.0f) {
            m_tot = fmaxf(m_tot, split_ml[(sp * kNcDsaHeads + h) * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float l = split_ml[(sp * kNcDsaHeads + h) * 2 + 1];
        if (l > 0.0f) {
            const float sc = nc_fast_exp(split_ml[(sp * kNcDsaHeads + h) * 2 + 0] - m_tot);
            l_tot += l * sc;
            o_tot += split_o[(sp * kNcDsaHeads + h) * 256 + d] * sc;
        }
    }
    out_bf16[h * 256 + d] = nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
}

// ============================================================================
// 5. Shortcut Latent MoE (512 Experts, Top-10, Algebraic Half-Rate NVFP4)
// ============================================================================

// NORMALIZED_SIGMOID router with score-space load-balancing bias (`routed_scale = 3.16`).
// 1 CTA of 512 threads (1 thread per expert). Deterministic tie-break: lower expert ID wins.
extern "C" __global__ void nc_moe_router_topk10(
    const float* __restrict__ logits,       // [512] F32
    const float* __restrict__ router_bias,  // [512] F32
    int* __restrict__ top_ids,              // [10] I32
    float* __restrict__ top_weights         // [10] F32
) {
    const int e = threadIdx.x; // 0..511
    const float prob = 1.0f / (1.0f + nc_fast_exp(-logits[e]));
    float score = prob + router_bias[e];

    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    __shared__ int   chosen_id[kNcMoeTopK];
    __shared__ float chosen_prob[kNcMoeTopK];
    __shared__ float s_prob[kNcMoeExperts];
    s_prob[e] = prob;
    __syncthreads();

    const int warp = e >> 5;
    const int lane = e & 31;

    for (int k = 0; k < kNcMoeTopK; ++k) {
        float bv = score;
        int bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = bv;
            s_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? s_val[lane] : -1.0e30f;
            int wi = (lane < 16) ? s_idx[lane] : 999999;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                chosen_id[k] = wi;
                chosen_prob[k] = s_prob[wi];
            }
        }
        __syncthreads();
        if (e == chosen_id[k]) {
            score = -1.0e30f;
        }
    }

    if (e == 0) {
        float sum_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < kNcMoeTopK; ++k) sum_p += chosen_prob[k];
        const float inv = (sum_p > 0.0f) ? (kNcMoeScale / sum_p) : 0.0f;
        #pragma unroll
        for (int k = 0; k < kNcMoeTopK; ++k) {
            top_ids[k] = chosen_id[k];
            top_weights[k] = chosen_prob[k] * inv;
        }
    }
}

// Algebraic Half-Rate NVFP4 MoE W1 + Clamped ReLU^2 -> FP16 [10, 4096].
// Loads F32 latent [768] directly and converts to FP16 in SMEM (eliminating separate f32->f16 launch!).
// Grid: (4096 / 8 = 512, 10), Block: 128 threads (8 half-warps = 8 rows/CTA, 16 lanes/row -> 100% active!).
extern "C" __global__ void nc_moe_nvfp4_w1_clamped_relu2(
    const uint8_t* __restrict__ w1_data,   // [512, 4096, 384]
    const uint8_t* __restrict__ w1_scale,  // [512, 4096, 24] UE4M3
    const float* __restrict__ w1_scale2,   // [512] F32
    const float* __restrict__ x_f32,       // [768] F32 (tail of moe_gate_down!)
    const int* __restrict__ top_ids,       // [10]
    uint16_t* __restrict__ mid_f16         // [10, 4096] FP16
) {
    const int slot = blockIdx.y; // 0..9
    const int eid = top_ids[slot];
    const int tid = threadIdx.x; // 0..127
    const int hw = tid >> 4;     // 0..7
    const int lane = tid & 15;   // 0..15
    const int row = blockIdx.x * 8 + hw;
    if (row >= kNcMoeHiddenDim) return;

    // Load X_f32 [768] -> FP16 in shared memory once per CTA (1,536 B): 128 threads x 6 elems = 768
    __shared__ uint16_t s_x_h[kNcMoeLatentDim];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int idx = i * 128 + tid;
        s_x_h[idx] = nc_f32_to_f16_rn(x_f32[idx]);
    }
    __syncthreads();
    const uint4* s_x = reinterpret_cast<const uint4*>(s_x_h);

    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + row;
    const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + row_idx * 384);
    const uint8_t* s_row = w1_scale + row_idx * 24;

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int sb = it * 16 + lane; // 0..47 (16-elem sub-block)
        const uint2 wv = w_row[sb];
        const uint4 x0 = s_x[sb * 2];
        const uint4 x1 = s_x[sb * 2 + 1];
        const float sc = nc_ue4m3_to_f32(s_row[sb >> 1]);
        acc = fmaf(nc_dot16_e2m1_h2_f32(wv, x0, x1), sc, acc);
    }
    acc = nc_halfwarp_sum(acc);
    if (lane == 0) {
        const float z = acc * w1_scale2[eid];
        mid_f16[slot * kNcMoeHiddenDim + row] = nc_f32_to_f16_rn(nc_clamped_relu2_16(z));
    }
}

// Parallel Expert-Sharded Algebraic Half-Rate NVFP4 MoE W2 -> partial [10, 768] F32.
// Grid: (768 / 8 = 96, 10) = 960 CTAs (8.7 full waves on 110 SMs, zero wave quantization!).
// Block: 256 threads (8 warps = 8 rows/CTA). Loads mid_f16[slot, 4096] (8 KiB) into SMEM ONCE per CTA!
extern "C" __global__ void nc_moe_nvfp4_w2_part(
    const uint8_t* __restrict__ w2_data,   // [512, 768, 2048]
    const uint8_t* __restrict__ w2_scale,  // [512, 768, 128] UE4M3
    const float* __restrict__ w2_scale2,   // [512] F32
    const uint16_t* __restrict__ mid_f16,  // [10, 4096] FP16
    const int* __restrict__ top_ids,       // [10]
    const float* __restrict__ top_weights, // [10]
    float* __restrict__ part_f32           // [10, 768] F32
) {
    const int slot = blockIdx.y; // 0..9
    const int eid = top_ids[slot];
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int row = blockIdx.x * 8 + warp;

    // Coalesced load of mid_f16[slot, 4096] (8,192 B = 512 uint4) into SMEM: 256 threads x 2 uint4!
    __shared__ uint4 s_mid[512];
    const uint4* mid_src = reinterpret_cast<const uint4*>(mid_f16 + slot * kNcMoeHiddenDim);
    s_mid[tid]       = mid_src[tid];
    s_mid[tid + 256] = mid_src[tid + 256];
    __syncthreads();

    if (row >= kNcMoeLatentDim) return;

    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeLatentDim + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + row_idx * 2048);
    const uint8_t* s_row = w2_scale + row_idx * 128;

    float acc = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = bi * 32 + lane; // 0..127
        const uint4 wv = w_row[blk];
        const uint2 w_lo = make_uint2(wv.x, wv.y);
        const uint2 w_hi = make_uint2(wv.z, wv.w);
        const float d0 = nc_dot16_e2m1_h2_f32(w_lo, s_mid[blk * 4 + 0], s_mid[blk * 4 + 1]);
        const float d1 = nc_dot16_e2m1_h2_f32(w_hi, s_mid[blk * 4 + 2], s_mid[blk * 4 + 3]);
        const float sc = nc_ue4m3_to_f32(s_row[blk]);
        acc = fmaf(d0 + d1, sc, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        part_f32[slot * kNcMoeLatentDim + row] = acc * (top_weights[slot] * w2_scale2[eid]);
    }
}

// Deterministic fixed-order Top-10 reduction + RMSNorm(768) -> BF16 (1 CTA of 256 threads).
// Replaces both serial W2 accum AND separate RMSNorm(768) with 0-ULP determinism!
extern "C" __global__ void nc_moe_w2_reduce_rmsnorm_768(
    const float* __restrict__ part_f32,   // [10, 768] F32
    const uint16_t* __restrict__ norm_w,  // [768] BF16
    uint16_t* __restrict__ dst_bf16,      // [768] BF16
    float eps
) {
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < kNcMoeTopK; ++slot) {
        const float* p = part_f32 + slot * kNcMoeLatentDim;
        v0 += p[tid];
        v1 += p[tid + 256];
        v2 += p[tid + 512];
    }
    float sq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / 768.0f) + eps);
    dst_bf16[tid]       = nc_f32_to_bf16_rn(v0 * inv * nc_bf16_to_f32(norm_w[tid]));
    dst_bf16[tid + 256] = nc_f32_to_bf16_rn(v1 * inv * nc_bf16_to_f32(norm_w[tid + 256]));
    dst_bf16[tid + 512] = nc_f32_to_bf16_rn(v2 * inv * nc_bf16_to_f32(norm_w[tid + 512]));
}

// ============================================================================
// 6. FP32 Logits Argmax (2-Stage Deterministic Argmax over 262,144 Vocab)
// ============================================================================

extern "C" __global__ void nc_argmax_stage1(
    const float* __restrict__ logits, // [V] F32
    float* __restrict__ block_vals,   // [gridDim.x]
    uint32_t* __restrict__ block_ids, // [gridDim.x]
    int V
) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 1024;
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = base + j * 256 + tid;
        if (idx < V) {
            const float v = logits[idx];
            if (v > bv || (v == bv && static_cast<uint32_t>(idx) < bi)) {
                bv = v;
                bi = static_cast<uint32_t>(idx);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1.0e30f;
        uint32_t wi = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_ids[blockIdx.x] = wi;
        }
    }
}

// Issue #1381: FTZ-immune integer sortable-key grammar-masked argmax stage 1.
// Reads raw IEEE-754 FP32 bits strictly read-only (0-bit mutation to `logits_bits`),
// packs valid allowed candidates into `(uint64_t(rank) << 32) | uint64_t(~id)` where:
//   - `-0.0` normalizes to `+0.0` (`0x00000000`)
//   - `NaN` (`(u & 0x7FFFFFFF) > 0x7F800000`) and `-Inf` (`0xFF800000`) map to key `0`
//   - finite negative maps to `rank = ~u` (`0x00800000..=0x7FFFFFFE`)
//   - non-negative (incl. `+0.0`, subnormals, `+Inf`) maps to `rank = u | 0x80000000`
// Guarantees bit-exact 0-ULP equivalence with CPU ascending `val > best_val` scan (ties -> smallest ID),
// even under NVRTC `--use_fast_math` FTZ. Always writes `block_keys[blockIdx.x]` (0 if empty).
extern "C" __global__ void nc_grammar_masked_argmax_stage1(
    const uint32_t* __restrict__ logits_bits, // [V] raw f32 bits (read-only)
    const uint32_t* __restrict__ allow_words, // [V/32] packed AllowBitset u32 words
    uint64_t* __restrict__ block_keys,        // [256] per-CTA max sortable key (0 = none)
    int V
) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 1024;
    uint64_t best = 0ULL;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = base + j * 256 + tid;
        if (idx < V) {
            const uint32_t w = allow_words[static_cast<uint32_t>(idx) >> 5];
            if ((w & (1u << (static_cast<uint32_t>(idx) & 31u))) != 0u) {
                const uint64_t key = leansonic::common::pack_masked_rank_key_from_bits_u64(
                    logits_bits[idx], static_cast<uint32_t>(idx));
                if (key > best) best = key;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        if (ok > best) best = ok;
    }
    __shared__ uint64_t sk[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sk[warp] = best;
    }
    __syncthreads();
    if (warp == 0) {
        uint64_t wk = (lane < 8) ? sk[lane] : 0ULL;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, wk, off);
            if (ok > wk) wk = ok;
        }
        if (lane == 0) {
            block_keys[blockIdx.x] = wk;
        }
    }
}

extern "C" __global__ void nc_argmax_stage2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_ids,
    uint32_t* __restrict__ out_tok_id,
    int* __restrict__ d_pos, // nullable; if non-null increments d_pos[0] += 1 inside CUDA Graph!
    int n_blocks
) {
    const int tid = threadIdx.x;
    float bv = (tid < n_blocks) ? block_vals[tid] : -1.0e30f;
    uint32_t bi = (tid < n_blocks) ? block_ids[tid] : 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1.0e30f;
        uint32_t wi = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            *out_tok_id = wi;
            if (d_pos != nullptr) {
                d_pos[0] += 1;
            }
        }
    }
}

// ============================================================================
// 7. Batched Prefill Kernels (cuBLASLt BF16 TC + Register-Resident GDP Chunk!)
// ============================================================================

extern "C" __global__ void nc_embed_wide_init_batch(
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    const uint32_t* __restrict__ tok_ids,  // [B]
    float* __restrict__ streams,           // [B, 3, 3072] F32
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kNcDim) return;
    const uint32_t raw_tid = tok_ids[b];
    const uint64_t tid = (raw_tid < static_cast<uint32_t>(kNcVocab))
        ? static_cast<uint64_t>(raw_tid)
        : 0ull;
    const float v = nc_bf16_to_f32(tok_embd[tid * kNcDim + d]);
    const int base = b * 3 * kNcDim + d;
    streams[base]              = v;
    streams[base + kNcDim]     = v;
    streams[base + 2 * kNcDim] = v;
}

extern "C" __global__ void nc_clamped_relu2_f32_to_bf16(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst_bf16[i] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(src_f32[i]));
    }
}

// Chunked GDP causal conv1d + SiLU over `B` tokens: keeps `s0, s1, s2` in registers across the entire chunk!
extern "C" __global__ void nc_gdp_conv_silu_chunk(
    const float* __restrict__ raw_in,    // [B, 18528] F32 (first 16896 cols are QKV)
    const uint16_t* __restrict__ conv_w, // [16896, 4] BF16
    float* __restrict__ conv_state,      // [16896, 3] F32
    float* __restrict__ conv_out,        // [B, 16896] F32
    int B
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kNcGdpConvCh) return;
    float* st = conv_state + c * 3;
    const uint16_t* cw = conv_w + c * 4;
    const float w0 = nc_bf16_to_f32(cw[0]);
    const float w1 = nc_bf16_to_f32(cw[1]);
    const float w2 = nc_bf16_to_f32(cw[2]);
    const float w3 = nc_bf16_to_f32(cw[3]);
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (int t = 0; t < B; ++t) {
        const float cur = raw_in[static_cast<size_t>(t) * 18528 + c];
        const float y = fmaf(w3, cur, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        conv_out[static_cast<size_t>(t) * kNcGdpConvCh + c] = nc_silu(y);
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Chunked Register-Resident 3x Householder GDP over `B` tokens!
// Loads S[h, 64, 128] ONCE into registers (16 floats/lane), executes ALL `3 * B` updates in registers
// with ZERO state DRAM traffic between tokens, and stores S back ONCE at the end of the chunk!
extern "C" __global__ void nc_gdp_householder3_chunk(
    const float* __restrict__ conv_out,   // [B, 16896] F32
    const float* __restrict__ raw_in,     // [B, 18528] F32 (gate @ 16896, beta @ 18432, decay @ 18504)
    const float* __restrict__ neg_exp_a,  // [24] F32
    const float* __restrict__ dt_bias,    // [24] F32
    const uint16_t* __restrict__ o_norm_w,// [1536] BF16
    float* __restrict__ state,            // [24, 64, 128] F32
    uint16_t* __restrict__ out_bf16,      // [B, 1536] BF16
    float eps_rms,
    int B
) {
    const int h = blockIdx.x; // 0..23
    if (h >= kNcGdpHeads) return;
    const int tid = threadIdx.x;  // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_out[64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;
    __shared__ float s_rms[2];

    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;
    // Load 4 v_rows x 4 k-elems = 16 floats/lane into registers ONCE for the entire chunk!
    float st0[4], st1[4], st2[4], st3[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* S_row = S_head + (warp * 4 + r) * kNcGdpDk;
        st0[r] = S_row[lane];
        st1[r] = S_row[lane + 32];
        st2[r] = S_row[lane + 64];
        st3[r] = S_row[lane + 96];
    }

    const float nea_h = neg_exp_a[h];
    const float dtb_h = dt_bias[h];
    const float onw_tid = (tid < 64) ? nc_bf16_to_f32(o_norm_w[h * kNcGdpDv + tid]) : 0.0f;

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out + static_cast<size_t>(t) * kNcGdpConvCh;
        const float* ri = raw_in + static_cast<size_t>(t) * 18528;
        const float* gate_raw = ri + kNcGdpConvCh;
        const float* beta_raw = gate_raw + kNcGdpVDim;
        const float* decay_raw = beta_raw + kNcGdpHeads * kNcGdpR;

        if (warp < 4) {
            const float* src = (warp == 0)
                ? (co + h * kNcGdpDk)
                : (co + 3072 + ((warp - 1) * kNcGdpHeads + h) * kNcGdpDk);
            float v0 = src[lane], v1 = src[lane + 32], v2 = src[lane + 64], v3 = src[lane + 96];
            float nsq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = rsqrtf(nsq + 1.0e-6f);
            float* dst = (warp == 0) ? s_q : s_k[warp - 1];
            dst[lane] = v0 * inv;
            dst[lane + 32] = v1 * inv;
            dst[lane + 64] = v2 * inv;
            dst[lane + 96] = v3 * inv;
        } else if (warp == 4 && lane < 3) {
            s_beta[lane] = 1.0f / (1.0f + nc_fast_exp(-beta_raw[lane * kNcGdpHeads + h]));
        } else if (warp == 5 && lane == 0) {
            const float x = decay_raw[h] + dtb_h;
            const float sp = nc_fast_softplus(x);
            s_decay = nc_fast_exp(nea_h * sp);
        }
        __syncthreads();

        const float q0 = s_q[lane],      q1 = s_q[lane + 32],      q2 = s_q[lane + 64],      q3 = s_q[lane + 96];
        const float k0_0 = s_k[0][lane], k0_1 = s_k[0][lane + 32], k0_2 = s_k[0][lane + 64], k0_3 = s_k[0][lane + 96];
        const float k1_0 = s_k[1][lane], k1_1 = s_k[1][lane + 32], k1_2 = s_k[1][lane + 64], k1_3 = s_k[1][lane + 96];
        const float k2_0 = s_k[2][lane], k2_1 = s_k[2][lane + 32], k2_2 = s_k[2][lane + 64], k2_3 = s_k[2][lane + 96];
        const float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
        const float dec = s_decay;
        const float* v_base = co + 3072 + 9216;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int v_row = warp * 4 + r;
            float s0 = st0[r] * dec;
            float s1 = st1[r] * dec;
            float s2 = st2[r] * dec;
            float s3 = st3[r] * dec;
            {
                const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
                const float d = beta0 * (v_base[(0 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                s0 = fmaf(d, k0_0, s0); s1 = fmaf(d, k0_1, s1); s2 = fmaf(d, k0_2, s2); s3 = fmaf(d, k0_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
                const float d = beta1 * (v_base[(1 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                s0 = fmaf(d, k1_0, s0); s1 = fmaf(d, k1_1, s1); s2 = fmaf(d, k1_2, s2); s3 = fmaf(d, k1_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
                const float d = beta2 * (v_base[(2 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                s0 = fmaf(d, k2_0, s0); s1 = fmaf(d, k2_1, s1); s2 = fmaf(d, k2_2, s2); s3 = fmaf(d, k2_3, s3);
            }
            st0[r] = s0; st1[r] = s1; st2[r] = s2; st3[r] = s3;
            const float o = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * kNcGdpQScale;
            if (lane == 0) {
                s_out[v_row] = o * nc_silu(gate_raw[h * kNcGdpDv + v_row]);
            }
        }
        __syncthreads();

        float val = 0.0f;
        if (tid < 64) {
            val = s_out[tid];
            const float sq_w = nc_warp_sum(val * val);
            if (lane == 0) s_rms[warp] = sq_w;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv = rsqrtf((s_rms[0] + s_rms[1]) * (1.0f / 64.0f) + eps_rms);
            out_bf16[static_cast<size_t>(t) * kNcGdpVDim + h * kNcGdpDv + tid] =
                nc_f32_to_bf16_rn(val * inv * onw_tid);
        }
        __syncthreads();
    }

    // Store updated state back to DRAM ONCE after the chunk!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float* S_row = S_head + (warp * 4 + r) * kNcGdpDk;
        S_row[lane]      = st0[r];
        S_row[lane + 32] = st1[r];
        S_row[lane + 64] = st2[r];
        S_row[lane + 96] = st3[r];
    }
}

// Batched DSA KV + Indexer K store (`grid = B`, `block = 256`).
extern "C" __global__ void nc_dsa_kv_and_idx_k_store_batch(
    const float* __restrict__ qkv_raw,    // [B, 4608] F32
    const float* __restrict__ idx_k_raw,  // [B, 128] F32
    const uint16_t* __restrict__ kn_w,
    const uint16_t* __restrict__ kn_b,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ idx_k_cache,
    const int* __restrict__ d_pos, // nullable; CUDA Graph device pos0
    int pos0,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int pos = ((d_pos != nullptr) ? d_pos[0] : pos0) + b;
    const int tid = threadIdx.x;
    const float* qkv = qkv_raw + static_cast<size_t>(b) * 4608;
    const float* ikr = idx_k_raw + static_cast<size_t>(b) * 128;

    k_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv[4096 + tid]);
    v_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv[4096 + 256 + tid]);

    __shared__ float s_sum[4], s_sq[4];
    float v = (tid < 128) ? ikr[tid] : 0.0f;
    if (tid < 128) {
        float wsum = nc_warp_sum(v);
        if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    }
    __syncthreads();
    float diff = 0.0f;
    if (tid < 128) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        diff = v - mean;
        float wsq = nc_warp_sum(diff * diff);
        if ((tid & 31) == 0) s_sq[tid >> 5] = wsq;
    }
    __syncthreads();
    if (tid < 128) {
        const float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float inv = rsqrtf(var + 1.0e-6f);
        const float out = diff * inv * nc_bf16_to_f32(kn_w[tid]) + nc_bf16_to_f32(kn_b[tid]);
        idx_k_cache[static_cast<size_t>(pos) * 128 + tid] = nc_f32_to_bf16_rn(out);
    }
}

// Causal batched MQA prefill (`grid = (16, B)`, `block = 256`, valid when `pos0 + B <= 2048`).
extern "C" __global__ void nc_dsa_mqa_prefill(
    const float* __restrict__ qkv_raw,    // [B, 4608] F32 (first 4096 = Q[16, 256])
    const uint16_t* __restrict__ k_cache, // [max_ctx, 256] BF16
    const uint16_t* __restrict__ v_cache, // [max_ctx, 256] BF16
    uint16_t* __restrict__ out_bf16,      // [B, 4096] BF16
    int pos0,
    int B
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= kNcDsaHeads || b >= B) return;
    const int n_attend = pos0 + b + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qh = qkv_raw + static_cast<size_t>(b) * 4608 + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int pos = warp; pos < n_attend; pos += 8) {
        const uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        float dot = 0.0f;
        dot = fmaf(qv[0], __int_as_float(static_cast<int>(kv.x << 16)),         dot);
        dot = fmaf(qv[1], __int_as_float(static_cast<int>(kv.x & 0xFFFF0000u)), dot);
        dot = fmaf(qv[2], __int_as_float(static_cast<int>(kv.y << 16)),         dot);
        dot = fmaf(qv[3], __int_as_float(static_cast<int>(kv.y & 0xFFFF0000u)), dot);
        dot = fmaf(qv[4], __int_as_float(static_cast<int>(kv.z << 16)),         dot);
        dot = fmaf(qv[5], __int_as_float(static_cast<int>(kv.z & 0xFFFF0000u)), dot);
        dot = fmaf(qv[6], __int_as_float(static_cast<int>(kv.w << 16)),         dot);
        dot = fmaf(qv[7], __int_as_float(static_cast<int>(kv.w & 0xFFFF0000u)), dot);
        dot = nc_warp_sum(dot);
        const float m_new = fmaxf(m_w, dot);
        const float alpha = nc_fast_exp(m_w - m_new);
        const float p = nc_fast_exp(dot - m_new);
        l_w = l_w * alpha + p;
        acc[0] = fmaf(p, __int_as_float(static_cast<int>(vv.x << 16)),         acc[0] * alpha);
        acc[1] = fmaf(p, __int_as_float(static_cast<int>(vv.x & 0xFFFF0000u)), acc[1] * alpha);
        acc[2] = fmaf(p, __int_as_float(static_cast<int>(vv.y << 16)),         acc[2] * alpha);
        acc[3] = fmaf(p, __int_as_float(static_cast<int>(vv.y & 0xFFFF0000u)), acc[3] * alpha);
        acc[4] = fmaf(p, __int_as_float(static_cast<int>(vv.z << 16)),         acc[4] * alpha);
        acc[5] = fmaf(p, __int_as_float(static_cast<int>(vv.z & 0xFFFF0000u)), acc[5] * alpha);
        acc[6] = fmaf(p, __int_as_float(static_cast<int>(vv.w << 16)),         acc[6] * alpha);
        acc[7] = fmaf(p, __int_as_float(static_cast<int>(vv.w & 0xFFFF0000u)), acc[7] * alpha);
        m_w = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    out_bf16[static_cast<size_t>(b) * 4096 + h * 256 + d] =
        nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
}

// Batched Top-10 Router (`grid = B`, `block = 512`, `gate_down [B, 1280]` F32).
extern "C" __global__ void nc_moe_router_topk10_batch(
    const float* __restrict__ gate_down,    // [B, 1280] F32 (first 512 = logits)
    const float* __restrict__ router_bias,  // [512] F32
    int* __restrict__ top_ids,              // [B, 10] I32
    float* __restrict__ top_weights,        // [B, 10] F32
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int e = threadIdx.x;
    const float* logits = gate_down + static_cast<size_t>(b) * (kNcMoeExperts + kNcMoeLatentDim);
    const float prob = 1.0f / (1.0f + nc_fast_exp(-logits[e]));
    float score = prob + router_bias[e];

    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    __shared__ int   chosen_id[kNcMoeTopK];
    __shared__ float chosen_prob[kNcMoeTopK];
    __shared__ float s_prob[kNcMoeExperts];
    s_prob[e] = prob;
    __syncthreads();

    const int warp = e >> 5;
    const int lane = e & 31;
    for (int k = 0; k < kNcMoeTopK; ++k) {
        float bv = score;
        int bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? s_val[lane] : -1.0e30f;
            int wi = (lane < 16) ? s_idx[lane] : 999999;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { chosen_id[k] = wi; chosen_prob[k] = s_prob[wi]; }
        }
        __syncthreads();
        if (e == chosen_id[k]) score = -1.0e30f;
    }
    if (e == 0) {
        float sum_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < kNcMoeTopK; ++k) sum_p += chosen_prob[k];
        const float inv = (sum_p > 0.0f) ? (kNcMoeScale / sum_p) : 0.0f;
        int* dst_i = top_ids + static_cast<size_t>(b) * kNcMoeTopK;
        float* dst_w = top_weights + static_cast<size_t>(b) * kNcMoeTopK;
        #pragma unroll
        for (int k = 0; k < kNcMoeTopK; ++k) {
            dst_i[k] = chosen_id[k];
            dst_w[k] = chosen_prob[k] * inv;
        }
    }
}

// Batched NVFP4 MoE W1 + Clamped ReLU^2 (`grid = (512, 10, B)`, `block = 128`).
extern "C" __global__ void nc_moe_nvfp4_w1_clamped_relu2_batch(
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const float* __restrict__ w1_scale2,
    const float* __restrict__ gate_down, // [B, 1280] F32 (latent @ +512)
    const int* __restrict__ top_ids,     // [B, 10]
    uint16_t* __restrict__ mid_f16       // [B, 10, 4096] FP16
) {
    const int b = blockIdx.z;
    const int slot = blockIdx.y;
    const int eid = top_ids[b * kNcMoeTopK + slot];
    if (eid < 0) return;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const int row = blockIdx.x * 8 + hw;
    if (row >= kNcMoeHiddenDim) return;

    const float* x_f32 = gate_down + static_cast<size_t>(b) * (kNcMoeExperts + kNcMoeLatentDim) + kNcMoeExperts;
    __shared__ uint16_t s_x_h[kNcMoeLatentDim];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int idx = i * 128 + tid;
        s_x_h[idx] = nc_f32_to_f16_rn(x_f32[idx]);
    }
    __syncthreads();
    const uint4* s_x = reinterpret_cast<const uint4*>(s_x_h);

    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + row;
    const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + row_idx * 384);
    const uint8_t* s_row = w1_scale + row_idx * 24;

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int sb = it * 16 + lane;
        const float sc = nc_ue4m3_to_f32(s_row[sb >> 1]);
        acc = fmaf(nc_dot16_e2m1_h2_f32(w_row[sb], s_x[sb * 2], s_x[sb * 2 + 1]), sc, acc);
    }
    acc = nc_halfwarp_sum(acc);
    if (lane == 0) {
        const float z = acc * w1_scale2[eid];
        mid_f16[(static_cast<size_t>(b) * kNcMoeTopK + slot) * kNcMoeHiddenDim + row] =
            nc_f32_to_f16_rn(nc_clamped_relu2_16(z));
    }
}

// Batched NVFP4 MoE W2 (`grid = (96, 10, B)`, `block = 256`).
extern "C" __global__ void nc_moe_nvfp4_w2_part_batch(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    const uint16_t* __restrict__ mid_f16,  // [B, 10, 4096] FP16
    const int* __restrict__ top_ids,       // [B, 10]
    const float* __restrict__ top_weights, // [B, 10]
    float* __restrict__ part_f32           // [B, 10, 768] F32
) {
    const int b = blockIdx.z;
    const int slot = blockIdx.y;
    const int eid = top_ids[b * kNcMoeTopK + slot];
    if (eid < 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    __shared__ uint4 s_mid[512];
    const uint4* mid_src = reinterpret_cast<const uint4*>(
        mid_f16 + (static_cast<size_t>(b) * kNcMoeTopK + slot) * kNcMoeHiddenDim);
    s_mid[tid]       = mid_src[tid];
    s_mid[tid + 256] = mid_src[tid + 256];
    __syncthreads();

    if (row >= kNcMoeLatentDim) return;
    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeLatentDim + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + row_idx * 2048);
    const uint8_t* s_row = w2_scale + row_idx * 128;

    float acc = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = bi * 32 + lane;
        const uint4 wv = w_row[blk];
        const float d0 = nc_dot16_e2m1_h2_f32(make_uint2(wv.x, wv.y), s_mid[blk * 4 + 0], s_mid[blk * 4 + 1]);
        const float d1 = nc_dot16_e2m1_h2_f32(make_uint2(wv.z, wv.w), s_mid[blk * 4 + 2], s_mid[blk * 4 + 3]);
        acc = fmaf(d0 + d1, nc_ue4m3_to_f32(s_row[blk]), acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        part_f32[(static_cast<size_t>(b) * kNcMoeTopK + slot) * kNcMoeLatentDim + row] =
            acc * (top_weights[b * kNcMoeTopK + slot] * w2_scale2[eid]);
    }
}

// Batched Deterministic Top-10 Reduce + RMSNorm(768) (`grid = B`, `block = 256`).
extern "C" __global__ void nc_moe_w2_reduce_rmsnorm_768_batch(
    const float* __restrict__ part_f32,   // [B, 10, 768] F32
    const uint16_t* __restrict__ norm_w,  // [768] BF16
    uint16_t* __restrict__ dst_bf16,      // [B, 768] BF16
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* base = part_f32 + static_cast<size_t>(b) * kNcMoeTopK * kNcMoeLatentDim;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < kNcMoeTopK; ++slot) {
        const float* p = base + slot * kNcMoeLatentDim;
        v0 += p[tid];
        v1 += p[tid + 256];
        v2 += p[tid + 512];
    }
    float sq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / 768.0f) + eps);
    uint16_t* dst = dst_bf16 + static_cast<size_t>(b) * kNcMoeLatentDim;
    dst[tid]       = nc_f32_to_bf16_rn(v0 * inv * nc_bf16_to_f32(norm_w[tid]));
    dst[tid + 256] = nc_f32_to_bf16_rn(v1 * inv * nc_bf16_to_f32(norm_w[tid + 256]));
    dst[tid + 512] = nc_f32_to_bf16_rn(v2 * inv * nc_bf16_to_f32(norm_w[tid + 512]));
}

// Single-read weight-sharing BF16 GEMV for small verify batches `2 <= B <= 4` (`#1270`):
// Loads every BF16 weight ONCE from GDDR7 and multiplies against all `B` activation rows in
// registers (4x less weight bandwidth than `nc_bf16_gemv` at B=4, 100% 0-ULP identical FMA order!).
extern "C" __global__ void nc_bf16_gemv_batch_wshare(
    const uint16_t* __restrict__ W,   // [M, K] BF16
    const uint16_t* __restrict__ X,   // [B, K] BF16
    void* __restrict__ out,           // [B, M] F32 (mode 0/1) or BF16 (mode 2/3)
    int M,
    int K,
    int B,                            // 1 <= B <= 4
    int mode
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_cta + warp;
    if (row >= M) return;

    const int n_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(row) * K);
    const uint4* x0 = reinterpret_cast<const uint4*>(X);
    const uint4* x1 = (B > 1) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(1) * K) : x0;
    const uint4* x2 = (B > 2) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(2) * K) : x0;
    const uint4* x3 = (B > 3) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = lane; i < n_vec; i += 32) {
        const uint4 wv = w_row[i];
        const float w0 = __int_as_float(static_cast<int>(wv.x << 16));
        const float w1 = __int_as_float(static_cast<int>(wv.x & 0xFFFF0000u));
        const float w2 = __int_as_float(static_cast<int>(wv.y << 16));
        const float w3 = __int_as_float(static_cast<int>(wv.y & 0xFFFF0000u));
        const float w4 = __int_as_float(static_cast<int>(wv.z << 16));
        const float w5 = __int_as_float(static_cast<int>(wv.z & 0xFFFF0000u));
        const float w6 = __int_as_float(static_cast<int>(wv.w << 16));
        const float w7 = __int_as_float(static_cast<int>(wv.w & 0xFFFF0000u));

        {
            const uint4 xv = x0[i];
            a0 = fmaf(w0, __int_as_float(static_cast<int>(xv.x << 16)),         a0);
            a0 = fmaf(w1, __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a0);
            a0 = fmaf(w2, __int_as_float(static_cast<int>(xv.y << 16)),         a0);
            a0 = fmaf(w3, __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a0);
            a0 = fmaf(w4, __int_as_float(static_cast<int>(xv.z << 16)),         a0);
            a0 = fmaf(w5, __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a0);
            a0 = fmaf(w6, __int_as_float(static_cast<int>(xv.w << 16)),         a0);
            a0 = fmaf(w7, __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a0);
        }
        if (B > 1) {
            const uint4 xv = x1[i];
            a1 = fmaf(w0, __int_as_float(static_cast<int>(xv.x << 16)),         a1);
            a1 = fmaf(w1, __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a1);
            a1 = fmaf(w2, __int_as_float(static_cast<int>(xv.y << 16)),         a1);
            a1 = fmaf(w3, __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a1);
            a1 = fmaf(w4, __int_as_float(static_cast<int>(xv.z << 16)),         a1);
            a1 = fmaf(w5, __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a1);
            a1 = fmaf(w6, __int_as_float(static_cast<int>(xv.w << 16)),         a1);
            a1 = fmaf(w7, __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a1);
        }
        if (B > 2) {
            const uint4 xv = x2[i];
            a2 = fmaf(w0, __int_as_float(static_cast<int>(xv.x << 16)),         a2);
            a2 = fmaf(w1, __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a2);
            a2 = fmaf(w2, __int_as_float(static_cast<int>(xv.y << 16)),         a2);
            a2 = fmaf(w3, __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a2);
            a2 = fmaf(w4, __int_as_float(static_cast<int>(xv.z << 16)),         a2);
            a2 = fmaf(w5, __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a2);
            a2 = fmaf(w6, __int_as_float(static_cast<int>(xv.w << 16)),         a2);
            a2 = fmaf(w7, __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a2);
        }
        if (B > 3) {
            const uint4 xv = x3[i];
            a3 = fmaf(w0, __int_as_float(static_cast<int>(xv.x << 16)),         a3);
            a3 = fmaf(w1, __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a3);
            a3 = fmaf(w2, __int_as_float(static_cast<int>(xv.y << 16)),         a3);
            a3 = fmaf(w3, __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a3);
            a3 = fmaf(w4, __int_as_float(static_cast<int>(xv.z << 16)),         a3);
            a3 = fmaf(w5, __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a3);
            a3 = fmaf(w6, __int_as_float(static_cast<int>(xv.w << 16)),         a3);
            a3 = fmaf(w7, __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a3);
        }
    }
    a0 = nc_warp_sum(a0);
    if (B > 1) a1 = nc_warp_sum(a1);
    if (B > 2) a2 = nc_warp_sum(a2);
    if (B > 3) a3 = nc_warp_sum(a3);
    if (lane == 0) {
        const float vals[4] = {a0, a1, a2, a3};
        for (int b = 0; b < B; ++b) {
            const size_t idx = static_cast<size_t>(b) * M + row;
            if (mode == 0) {
                reinterpret_cast<float*>(out)[idx] = vals[b];
            } else if (mode == 1) {
                reinterpret_cast<float*>(out)[idx] += vals[b];
            } else if (mode == 2) {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(vals[b]);
            } else {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(vals[b]));
            }
        }
    }
}

// ============================================================================
// 8. Phase 2 (`#1270`): DualSlotReplaySSM GDP Verify/Commit + Native 3-Token MTP
// ============================================================================

// Compact GDP replay record layout per head per token (`580` floats/head, `13,920` floats/layer/tok):
//   [0..384):   k_norm[3][128] (already L2-normalized!)
//   [384..576): v[3][64]
//   [576..579): beta[3] (post-sigmoid)
//   [579]:      decay (post-exp)
constexpr int kNcGdpReplayHeadFloats = leansonic::verified::kNcGdpReplayHeadFloats1501;
constexpr int kNcGdpReplayLayerFloats = leansonic::verified::kNcGdpReplayLayerFloats1501; // 13,920

// Read-only batched Conv1d (k=4) + SiLU for speculative verify (`B <= 4`).
// Keeps `conv_state` untouched at `pos0` (0 B pre-verify snapshot!), writes compact raw QKV
// inputs to `conv_replay[B, 16896]`, and optionally writes final state to `conv_state_alt`
// so full-accept commits via O(1) pointer swap! Exact 0-ULP partner to `nc_gdp_conv_silu_step`.
extern "C" __global__ void nc_gdp_conv_silu_verify_b(
    const float* __restrict__ raw_in,     // [B, 18528] F32
    const uint16_t* __restrict__ conv_w,  // [16896, 4] BF16
    const float* __restrict__ conv_state, // [16896, 3] F32 (READ-ONLY at pos0!)
    float* __restrict__ conv_state_alt,   // [16896, 3] F32 or nullptr (receives pos0 + B!)
    float* __restrict__ conv_replay,      // [B, 16896] F32 (compact raw inputs for partial commit)
    float* __restrict__ conv_out,         // [B, 16896] F32 (post-SiLU)
    int B
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kNcGdpConvCh) return;
    const float* st = conv_state + c * 3;
    const uint16_t* cw = conv_w + c * 4;
    const float w0 = nc_bf16_to_f32(cw[0]);
    const float w1 = nc_bf16_to_f32(cw[1]);
    const float w2 = nc_bf16_to_f32(cw[2]);
    const float w3 = nc_bf16_to_f32(cw[3]);
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    for (int t = 0; t < B; ++t) {
        const float cur = raw_in[static_cast<size_t>(t) * kNcGdpInRows + c];
        if (conv_replay != nullptr) {
            conv_replay[static_cast<size_t>(t) * kNcGdpConvCh + c] = cur;
        }
        float y = w0 * s0;
        y = fmaf(w1, s1, y);
        y = fmaf(w2, s2, y);
        y = fmaf(w3, cur, y);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        conv_out[static_cast<size_t>(t) * kNcGdpConvCh + c] = nc_silu(y);
    }
    if (conv_state_alt != nullptr) {
        float* dst = conv_state_alt + c * 3;
        dst[0] = s0;
        dst[1] = s1;
        dst[2] = s2;
    }
}

// In-place Conv1d commit of `k` accepted tokens (`1 <= k <= B`) from compact `conv_replay`.
extern "C" __global__ void nc_gdp_conv_commit_b(
    const float* __restrict__ conv_replay, // [B, 16896] F32
    float* __restrict__ conv_state,        // [16896, 3] F32 (updated in-place from pos0 -> pos0+k)
    int k_steps
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kNcGdpConvCh) return;
    float* st = conv_state + c * 3;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (int t = 0; t < k_steps; ++t) {
        const float cur = conv_replay[static_cast<size_t>(t) * kNcGdpConvCh + c];
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// DualSlotReplaySSM / ReadOnlyReplaySSM GDP Verify (`grid = 24`, `block = 512`, `B <= 4`).
// Loads `state_cur` ONCE into registers (`0 B` pre-verify snapshot!), records compact normalized
// `(k_norm[3,128], v[3,64], beta[3], decay)` (`55.68 KiB`/layer/tok) into `replay_buf`, and
// optionally writes final state (`pos0 + B`) into `state_alt` for `O(1)` full-accept swap!
// Exact `0-ULP` bitwise partner to `nc_gdp_householder3_step`.
extern "C" __global__ __launch_bounds__(512, 2) void nc_gdp_householder3_verify_b(
    const float* __restrict__ conv_out,   // [B, 16896] F32
    const float* __restrict__ raw_in,     // [B, 18528] F32
    const float* __restrict__ neg_exp_a,  // [24] F32
    const float* __restrict__ dt_bias,    // [24] F32
    const uint16_t* __restrict__ o_norm_w,// [1536] BF16
    const float* __restrict__ state_cur,  // [24, 64, 128] F32 (READ-ONLY at pos0!)
    float* __restrict__ state_alt,        // [24, 64, 128] F32 or nullptr (receives pos0 + B!)
    float* __restrict__ replay_buf,       // [B, 24, 580] F32 compact replay record
    uint16_t* __restrict__ out_bf16,      // [B, 1536] BF16
    float eps_rms,
    int B
) {
    const int h = blockIdx.x;
    if (h >= kNcGdpHeads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_out[64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;
    __shared__ float s_rms[2];

    const float nea_h = neg_exp_a[h];
    const float dtb_h = dt_bias[h];
    const float onw_tid = (tid < 64) ? nc_bf16_to_f32(o_norm_w[h * kNcGdpDv + tid]) : 0.0f;
    const float* S_cur_head = state_cur + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;

    float st0[4], st1[4], st2[4], st3[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* S_row = S_cur_head + (warp * 4 + r) * kNcGdpDk;
        st0[r] = S_row[lane];
        st1[r] = S_row[lane + 32];
        st2[r] = S_row[lane + 64];
        st3[r] = S_row[lane + 96];
    }

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out + static_cast<size_t>(t) * kNcGdpConvCh;
        const float* ri = raw_in + static_cast<size_t>(t) * kNcGdpInRows;
        const float* gate_raw = ri + kNcGdpConvCh;
        const float* beta_raw = gate_raw + kNcGdpVDim;
        const float* decay_raw = beta_raw + kNcGdpHeads * kNcGdpR;
        const float* v_base = co + 3072 + 9216;
        float* rep_h = (replay_buf != nullptr)
            ? (replay_buf + static_cast<size_t>(t) * kNcGdpReplayLayerFloats + h * kNcGdpReplayHeadFloats)
            : nullptr;

        if (warp < 4) {
            const float* src = (warp == 0)
                ? (co + h * kNcGdpDk)
                : (co + 3072 + ((warp - 1) * kNcGdpHeads + h) * kNcGdpDk);
            float v0 = src[lane];
            float v1 = src[lane + 32];
            float v2 = src[lane + 64];
            float v3 = src[lane + 96];
            float nsq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = rsqrtf(nsq + 1.0e-6f);
            float* dst = (warp == 0) ? s_q : s_k[warp - 1];
            const float nv0 = v0 * inv;
            const float nv1 = v1 * inv;
            const float nv2 = v2 * inv;
            const float nv3 = v3 * inv;
            dst[lane]      = nv0;
            dst[lane + 32] = nv1;
            dst[lane + 64] = nv2;
            dst[lane + 96] = nv3;
            if (warp >= 1 && rep_h != nullptr) {
                float* rk = rep_h + (warp - 1) * 128;
                rk[lane]      = nv0;
                rk[lane + 32] = nv1;
                rk[lane + 64] = nv2;
                rk[lane + 96] = nv3;
            }
        } else if (warp == 4 && lane < 3) {
            const float bv = 1.0f / (1.0f + nc_fast_exp(-beta_raw[lane * kNcGdpHeads + h]));
            s_beta[lane] = bv;
            if (rep_h != nullptr) rep_h[576 + lane] = bv;
        } else if (warp == 5 && lane == 0) {
            const float dv = nc_fast_exp(nea_h * nc_fast_softplus(decay_raw[h] + dtb_h));
            s_decay = dv;
            if (rep_h != nullptr) rep_h[579] = dv;
        } else if (warp >= 6 && warp < 12) {
            const int u = (warp - 6) >> 1;
            const int vi = ((warp - 6) & 1) * 32 + lane;
            const float vv = v_base[(u * kNcGdpHeads + h) * kNcGdpDv + vi];
            s_v[u][vi] = vv;
            if (rep_h != nullptr) rep_h[384 + u * 64 + vi] = vv;
        }
        __syncthreads();

        const float q0 = s_q[lane],      q1 = s_q[lane + 32],      q2 = s_q[lane + 64],      q3 = s_q[lane + 96];
        const float k0_0 = s_k[0][lane], k0_1 = s_k[0][lane + 32], k0_2 = s_k[0][lane + 64], k0_3 = s_k[0][lane + 96];
        const float k1_0 = s_k[1][lane], k1_1 = s_k[1][lane + 32], k1_2 = s_k[1][lane + 64], k1_3 = s_k[1][lane + 96];
        const float k2_0 = s_k[2][lane], k2_1 = s_k[2][lane + 32], k2_2 = s_k[2][lane + 64], k2_3 = s_k[2][lane + 96];
        const float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
        const float dec = s_decay;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int v_row = warp * 4 + r;
            float s0 = st0[r] * dec;
            float s1 = st1[r] * dec;
            float s2 = st2[r] * dec;
            float s3 = st3[r] * dec;

            {
                const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
                const float d = beta0 * (s_v[0][v_row] - pred);
                s0 = fmaf(d, k0_0, s0);
                s1 = fmaf(d, k0_1, s1);
                s2 = fmaf(d, k0_2, s2);
                s3 = fmaf(d, k0_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
                const float d = beta1 * (s_v[1][v_row] - pred);
                s0 = fmaf(d, k1_0, s0);
                s1 = fmaf(d, k1_1, s1);
                s2 = fmaf(d, k1_2, s2);
                s3 = fmaf(d, k1_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
                const float d = beta2 * (s_v[2][v_row] - pred);
                s0 = fmaf(d, k2_0, s0);
                s1 = fmaf(d, k2_1, s1);
                s2 = fmaf(d, k2_2, s2);
                s3 = fmaf(d, k2_3, s3);
            }

            st0[r] = s0; st1[r] = s1; st2[r] = s2; st3[r] = s3;

            const float o = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * kNcGdpQScale;
            if (lane == 0) {
                s_out[v_row] = o * nc_silu(gate_raw[h * kNcGdpDv + v_row]);
            }
        }
        __syncthreads();

        float val = 0.0f;
        if (tid < 64) {
            val = s_out[tid];
            const float sq_w = nc_warp_sum(val * val);
            if (lane == 0) s_rms[warp] = sq_w;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv = rsqrtf((s_rms[0] + s_rms[1]) * (1.0f / 64.0f) + eps_rms);
            out_bf16[static_cast<size_t>(t) * kNcGdpVDim + h * kNcGdpDv + tid] =
                nc_f32_to_bf16_rn(val * inv * onw_tid);
        }
        __syncthreads();
    }

    if (state_alt != nullptr) {
        float* S_alt_head = state_alt + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float* S_row = S_alt_head + (warp * 4 + r) * kNcGdpDk;
            S_row[lane]      = st0[r];
            S_row[lane + 32] = st1[r];
            S_row[lane + 64] = st2[r];
            S_row[lane + 96] = st3[r];
        }
    }
}

// Compact 0-ULP GDP State Commit/Replay (`grid = 24`, `block = 512`).
// Advances `state` in-place from `pos0` -> `pos0 + k_steps` using pre-normalized compact
// `[k_steps, 24, 580]` replay records (zero SFU / zero L2-norm recomputation!).
extern "C" __global__ __launch_bounds__(512, 2) void nc_gdp_replay_commit_r3(
    const float* __restrict__ replay_buf, // [B, 24, 580] F32
    float* __restrict__ state,            // [24, 64, 128] F32 (in-place update)
    int k_steps
) {
    const int h = blockIdx.x;
    if (h >= kNcGdpHeads) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;
    float st0[4], st1[4], st2[4], st3[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* S_row = S_head + (warp * 4 + r) * kNcGdpDk;
        st0[r] = S_row[lane];
        st1[r] = S_row[lane + 32];
        st2[r] = S_row[lane + 64];
        st3[r] = S_row[lane + 96];
    }

    for (int t = 0; t < k_steps; ++t) {
        const float* rep_h = replay_buf
            + static_cast<size_t>(t) * kNcGdpReplayLayerFloats
            + h * kNcGdpReplayHeadFloats;
        if (warp < 3) {
            const float* rk = rep_h + warp * 128;
            s_k[warp][lane]      = rk[lane];
            s_k[warp][lane + 32] = rk[lane + 32];
            s_k[warp][lane + 64] = rk[lane + 64];
            s_k[warp][lane + 96] = rk[lane + 96];
        } else if (warp == 3 && lane < 3) {
            s_beta[lane] = rep_h[576 + lane];
        } else if (warp == 4 && lane == 0) {
            s_decay = rep_h[579];
        } else if (warp >= 5 && warp < 11) {
            const int u = (warp - 5) >> 1;
            const int vi = ((warp - 5) & 1) * 32 + lane;
            s_v[u][vi] = rep_h[384 + u * 64 + vi];
        }
        __syncthreads();

        const float k0_0 = s_k[0][lane], k0_1 = s_k[0][lane + 32], k0_2 = s_k[0][lane + 64], k0_3 = s_k[0][lane + 96];
        const float k1_0 = s_k[1][lane], k1_1 = s_k[1][lane + 32], k1_2 = s_k[1][lane + 64], k1_3 = s_k[1][lane + 96];
        const float k2_0 = s_k[2][lane], k2_1 = s_k[2][lane + 32], k2_2 = s_k[2][lane + 64], k2_3 = s_k[2][lane + 96];
        const float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
        const float dec = s_decay;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int v_row = warp * 4 + r;
            float s0 = st0[r] * dec;
            float s1 = st1[r] * dec;
            float s2 = st2[r] * dec;
            float s3 = st3[r] * dec;

            {
                const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
                const float d = beta0 * (s_v[0][v_row] - pred);
                s0 = fmaf(d, k0_0, s0); s1 = fmaf(d, k0_1, s1); s2 = fmaf(d, k0_2, s2); s3 = fmaf(d, k0_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
                const float d = beta1 * (s_v[1][v_row] - pred);
                s0 = fmaf(d, k1_0, s0); s1 = fmaf(d, k1_1, s1); s2 = fmaf(d, k1_2, s2); s3 = fmaf(d, k1_3, s3);
            }
            {
                const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
                const float d = beta2 * (s_v[2][v_row] - pred);
                s0 = fmaf(d, k2_0, s0); s1 = fmaf(d, k2_1, s1); s2 = fmaf(d, k2_2, s2); s3 = fmaf(d, k2_3, s3);
            }
            st0[r] = s0; st1[r] = s1; st2[r] = s2; st3[r] = s3;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float* S_row = S_head + (warp * 4 + r) * kNcGdpDk;
        S_row[lane]      = st0[r];
        S_row[lane + 32] = st1[r];
        S_row[lane + 64] = st2[r];
        S_row[lane + 96] = st3[r];
    }
}

// Wide Residual final readout outputting BOTH pre-norm raw F32 hidden `h_raw` (for MTP!) and
// RMSNorm'd BF16 `out_bf16` (for LM head) in a single pass (`grid = B`, `block = 256`).
extern "C" __global__ void nc_wide_write_read_final_with_h(
    float* __restrict__ streams,          // [B, 3, 3072] updated in-place
    const float* __restrict__ update,     // [B, 3072]
    float ret0, float ret1, float ret2,
    float ww0, float ww1, float ww2,
    float rw0, float rw1, float rw2,
    const uint16_t* __restrict__ norm_w,  // [3072]
    float* __restrict__ h_raw_f32,        // [B, 3072] F32 (pre-norm readout for MTP)
    uint16_t* __restrict__ out_bf16,      // [B, 3072] BF16 (post-norm for LM head)
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    float4* s0 = reinterpret_cast<float4*>(streams + (b * 3 + 0) * kNcDim);
    float4* s1 = reinterpret_cast<float4*>(streams + (b * 3 + 1) * kNcDim);
    float4* s2 = reinterpret_cast<float4*>(streams + (b * 3 + 2) * kNcDim);
    const float4* upd = reinterpret_cast<const float4*>(update + b * kNcDim);
    float4* hdst = reinterpret_cast<float4*>(h_raw_f32 + b * kNcDim);

    float4 vals[3];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid;
        const float4 u = upd[vidx];
        const float4 o0 = s0[vidx];
        const float4 o1 = s1[vidx];
        const float4 o2 = s2[vidx];
        const float4 n0 = make_float4(fmaf(ret0, o0.x, ww0 * u.x), fmaf(ret0, o0.y, ww0 * u.y),
                                      fmaf(ret0, o0.z, ww0 * u.z), fmaf(ret0, o0.w, ww0 * u.w));
        const float4 n1 = make_float4(fmaf(ret1, o1.x, ww1 * u.x), fmaf(ret1, o1.y, ww1 * u.y),
                                      fmaf(ret1, o1.z, ww1 * u.z), fmaf(ret1, o1.w, ww1 * u.w));
        const float4 n2 = make_float4(fmaf(ret2, o2.x, ww2 * u.x), fmaf(ret2, o2.y, ww2 * u.y),
                                      fmaf(ret2, o2.z, ww2 * u.z), fmaf(ret2, o2.w, ww2 * u.w));
        s0[vidx] = n0; s1[vidx] = n1; s2[vidx] = n2;
        const float4 v = make_float4(
            rw0 * n0.x + rw1 * n1.x + rw2 * n2.x,
            rw0 * n0.y + rw1 * n1.y + rw2 * n2.y,
            rw0 * n0.z + rw1 * n1.z + rw2 * n2.z,
            rw0 * n0.w + rw1 * n1.w + rw2 * n2.w);
        vals[i] = v;
        hdst[vidx] = v;
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    sum_sq = nc_warp_sum(sum_sq);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    float total = (lane < 8) ? smem[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(total) * (1.0f / static_cast<float>(kNcDim)) + eps);

    const uint2* nw_v = reinterpret_cast<const uint2*>(norm_w);
    uint2* dst_v = reinterpret_cast<uint2*>(out_bf16 + b * kNcDim);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int vidx = i * 256 + tid;
        const uint2 nw = nw_v[vidx];
        const float4 v = vals[i];
        const uint16_t b0 = nc_f32_to_bf16_rn(v.x * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.x & 0xFFFFu)));
        const uint16_t b1 = nc_f32_to_bf16_rn(v.y * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.x >> 16)));
        const uint16_t b2 = nc_f32_to_bf16_rn(v.z * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.y & 0xFFFFu)));
        const uint16_t b3 = nc_f32_to_bf16_rn(v.w * inv * nc_bf16_to_f32(static_cast<uint16_t>(nw.y >> 16)));
        dst_v[vidx] = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                 static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

// MTP input fusion: `RMSNorm(h_in, norm_h)` & `RMSNorm(tok_embd[tok], norm_e)` concatenated -> `[6144]` BF16.
// `e_first == 0` -> `[h_norm, e_norm]`, `e_first != 0` -> `[e_norm, h_norm]`.
// `h_is_bf16 != 0` reads `h_in` as BF16 `[3072]` instead of F32 `[3072]`.
extern "C" __global__ void nc_mtp_concat_norm(
    const void* __restrict__ h_in,         // [3072] F32 (or BF16 if h_is_bf16 != 0)
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    uint32_t tok_id,
    const uint16_t* __restrict__ norm_h,   // [3072] BF16
    const uint16_t* __restrict__ norm_e,   // [3072] BF16
    uint16_t* __restrict__ out_6144_bf16,  // [6144] BF16
    float eps,
    int e_first,
    int h_is_bf16
) {
    const int tid = threadIdx.x;
    const uint16_t* e_row = tok_embd + static_cast<uint64_t>(tok_id) * kNcDim;
    const float* h_f32 = reinterpret_cast<const float*>(h_in);
    const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(h_in);
    float hv[12], ev[12];
    float sq_h = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        const float h = h_is_bf16 ? nc_bf16_to_f32(h_bf16[d]) : h_f32[d];
        const float e = nc_bf16_to_f32(e_row[d]);
        hv[i] = h;
        ev[i] = e;
        sq_h = fmaf(h, h, sq_h);
        sq_e = fmaf(e, e, sq_e);
    }
    sq_h = nc_warp_sum(sq_h);
    sq_e = nc_warp_sum(sq_e);
    __shared__ float sm_h[8], sm_e[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { sm_h[warp] = sq_h; sm_e[warp] = sq_e; }
    __syncthreads();
    float th = (lane < 8) ? sm_h[lane] : 0.0f;
    float te = (lane < 8) ? sm_e[lane] : 0.0f;
    const float inv_h = rsqrtf(nc_warp_sum(th) * (1.0f / static_cast<float>(kNcDim)) + eps);
    const float inv_e = rsqrtf(nc_warp_sum(te) * (1.0f / static_cast<float>(kNcDim)) + eps);
    uint16_t* dst_h = out_6144_bf16 + (e_first ? kNcDim : 0);
    uint16_t* dst_e = out_6144_bf16 + (e_first ? 0 : kNcDim);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        dst_h[d] = nc_f32_to_bf16_rn(hv[i] * inv_h * nc_bf16_to_f32(norm_h[d]));
        dst_e[d] = nc_f32_to_bf16_rn(ev[i] * inv_e * nc_bf16_to_f32(norm_e[d]));
    }
}

// Issue #1421: Device-chained MTP input fusion for fixed-depth (`d in {2, 3}`, `tau = 0`) native MTP.
// - `step_j == 0`: consumes `cur_tok` passed by value AND thread 0 stores `tok_ids_dev[0] = cur_tok`.
// - `step_j > 0`: reads `tok_ids_dev[step_j]` directly from device memory (written by step `step_j - 1`).
// - Bounds-checks `raw_tok < vocab_size` BEFORE dereferencing `tok_embd` (leaving `tok_ids_dev[step_j]`
//   intact so post-verify pinned D2H validation deterministically rejects any abnormal ID as an error).
extern "C" __global__ void nc_mtp_concat_norm_chain(
    const void* __restrict__ h_in,         // [3072] F32 (or BF16 if h_is_bf16 != 0)
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    uint32_t* __restrict__ tok_ids_dev,    // prefill_tok_ids_dev [>= 4]
    uint32_t cur_tok,                      // host current token ID (used at step_j == 0)
    int step_j,                            // 0..2
    uint32_t vocab_size,                   // 262144
    const uint16_t* __restrict__ norm_h,   // [3072] BF16
    const uint16_t* __restrict__ norm_e,   // [3072] BF16
    uint16_t* __restrict__ out_6144_bf16,  // [6144] BF16
    float eps,
    int e_first,
    int h_is_bf16
) {
    const int tid = threadIdx.x;
    uint32_t raw_tok;
    if (step_j == 0) {
        raw_tok = cur_tok;
        if (tid == 0) {
            tok_ids_dev[0] = cur_tok;
        }
    } else {
        raw_tok = tok_ids_dev[step_j];
    }
    const uint32_t safe_tok = (raw_tok < vocab_size) ? raw_tok : 0u;
    const uint16_t* e_row = tok_embd + static_cast<uint64_t>(safe_tok) * kNcDim;
    const float* h_f32 = reinterpret_cast<const float*>(h_in);
    const uint16_t* h_bf16 = reinterpret_cast<const uint16_t*>(h_in);
    float hv[12], ev[12];
    float sq_h = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        const float h = h_is_bf16 ? nc_bf16_to_f32(h_bf16[d]) : h_f32[d];
        const float e = nc_bf16_to_f32(e_row[d]);
        hv[i] = h;
        ev[i] = e;
        sq_h = fmaf(h, h, sq_h);
        sq_e = fmaf(e, e, sq_e);
    }
    sq_h = nc_warp_sum(sq_h);
    sq_e = nc_warp_sum(sq_e);
    __shared__ float sm_h[8], sm_e[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { sm_h[warp] = sq_h; sm_e[warp] = sq_e; }
    __syncthreads();
    float th = (lane < 8) ? sm_h[lane] : 0.0f;
    float te = (lane < 8) ? sm_e[lane] : 0.0f;
    const float inv_h = rsqrtf(nc_warp_sum(th) * (1.0f / static_cast<float>(kNcDim)) + eps);
    const float inv_e = rsqrtf(nc_warp_sum(te) * (1.0f / static_cast<float>(kNcDim)) + eps);
    uint16_t* dst_h = out_6144_bf16 + (e_first ? kNcDim : 0);
    uint16_t* dst_e = out_6144_bf16 + (e_first ? 0 : kNcDim);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        dst_h[d] = nc_f32_to_bf16_rn(hv[i] * inv_h * nc_bf16_to_f32(norm_h[d]));
        dst_e[d] = nc_f32_to_bf16_rn(ev[i] * inv_e * nc_bf16_to_f32(norm_e[d]));
    }
}

// Single-stream RMSNorm (and optional residual add `x += upd` when `upd != nullptr`) -> 1 or 2 BF16 outputs.
extern "C" __global__ void nc_single_rmsnorm_dual(
    float* __restrict__ x_f32,             // [3072] F32 (updated in-place if upd != nullptr)
    const float* __restrict__ upd_f32,     // [3072] F32 or nullptr
    const uint16_t* __restrict__ norm_wa,  // [3072] BF16
    uint16_t* __restrict__ out_a_bf16,     // [3072] BF16
    const uint16_t* __restrict__ norm_wb,  // [3072] BF16 or nullptr
    uint16_t* __restrict__ out_b_bf16,     // [3072] BF16 or nullptr
    float eps
) {
    const int tid = threadIdx.x;
    float vals[12];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        float v = x_f32[d];
        if (upd_f32 != nullptr) {
            v += upd_f32[d];
            x_f32[d] = v;
        }
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = nc_warp_sum(sq);
    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / static_cast<float>(kNcDim)) + eps);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        out_a_bf16[d] = nc_f32_to_bf16_rn(vals[i] * inv * nc_bf16_to_f32(norm_wa[d]));
        if (norm_wb != nullptr && out_b_bf16 != nullptr) {
            out_b_bf16[d] = nc_f32_to_bf16_rn(vals[i] * inv * nc_bf16_to_f32(norm_wb[d]));
        }
    }
}

// Batched Deterministic Argmax Stage 1 (`grid = (256, B)`, `block = 256`).
extern "C" __global__ void nc_argmax_batch_stage1(
    const float* __restrict__ logits, // [B, vocab] F32
    float* __restrict__ block_vals,   // [B, 256] F32
    uint32_t* __restrict__ block_ids, // [B, 256] U32
    int vocab,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const float* row = logits + static_cast<size_t>(b) * vocab;
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 1024;
    float bv = -1.0e38f;
    uint32_t bi = 0xFFFFFFFFu;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + i * 256 + tid;
        if (idx < vocab) {
            const float v = row[idx];
            if (v > bv || (v == bv && static_cast<uint32_t>(idx) < bi)) {
                bv = v;
                bi = static_cast<uint32_t>(idx);
            }
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1.0e38f;
        uint32_t wi = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            block_vals[b * 256 + blockIdx.x] = wv;
            block_ids[b * 256 + blockIdx.x] = wi;
        }
    }
}

// Batched Deterministic Argmax Stage 2 (`grid = (B, 1)`, `block = 256`).
extern "C" __global__ void nc_argmax_batch_stage2(
    const float* __restrict__ block_vals, // [B, n_blocks] F32
    const uint32_t* __restrict__ block_ids,// [B, n_blocks] U32
    uint32_t* __restrict__ out_toks,       // [B] U32
    int n_blocks,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    float bv = (tid < n_blocks) ? block_vals[b * 256 + tid] : -1.0e38f;
    uint32_t bi = (tid < n_blocks) ? block_ids[b * 256 + tid] : 0xFFFFFFFFu;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sv[lane] : -1.0e38f;
        uint32_t wi = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out_toks[b] = wi;
    }
}

// ============================================================================
// 9. Stage 1+2 Pro 4500 Kernels: Host-Embed Rows, MXFP8, NVFP4 & Margin Argmax
// ============================================================================

// Initialize Wide Residual streams `[B, 3, 3072]` from pre-gathered BF16 rows `[B, 3072]`
// (used when `tok_embeddings` `1.50 GiB` lives in Pinned Host RAM on <= 32 GiB GPUs!).
extern "C" __global__ void nc_embed_wide_init_rows(
    const uint16_t* __restrict__ rows_bf16, // [B, 3072] BF16
    float* __restrict__ streams,            // [B, 3, 3072] F32
    int B
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= kNcDim) return;
    const float v = nc_bf16_to_f32(rows_bf16[static_cast<size_t>(b) * kNcDim + d]);
    float* dst = streams + static_cast<size_t>(b) * 3 * kNcDim;
    dst[d]              = v;
    dst[kNcDim + d]     = v;
    dst[2 * kNcDim + d] = v;
}

__device__ __forceinline__ uint32_t nc_e4m3x2_to_f16x2(uint16_t w2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(w2));
    return h2;
#else
    return 0u;
#endif
}

__device__ __forceinline__ uint4 nc_bf16_u4_to_f16_u4(const uint4& xv) {
    const uint16_t h0 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.x << 16)));
    const uint16_t h1 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)));
    const uint16_t h2 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.y << 16)));
    const uint16_t h3 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)));
    const uint16_t h4 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.z << 16)));
    const uint16_t h5 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)));
    const uint16_t h6 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.w << 16)));
    const uint16_t h7 = nc_f32_to_f16_rn(__int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)));
    return make_uint4(
        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16),
        static_cast<uint32_t>(h4) | (static_cast<uint32_t>(h5) << 16),
        static_cast<uint32_t>(h6) | (static_cast<uint32_t>(h7) << 16));
}

// Lossless MXFP8 (`E4M3` data `[M, K]` + `UE8M0` scale `[M, K/32]`) weight-sharing GEMV for `1 <= B <= 4`.
extern "C" __global__ void nc_mxfp8_gemv_batch_wshare(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int B,
    int mode
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_cta + warp;
    if (row >= M) return;

    const int n_chunks16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_data + static_cast<uint64_t>(row) * K);
    const uint8_t* s_row = W_scale + static_cast<uint64_t>(row) * (K >> 5);
    const uint4* x0 = reinterpret_cast<const uint4*>(X);
    const uint4* x1 = (B > 1) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(1) * K) : x0;
    const uint4* x2 = (B > 2) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(2) * K) : x0;
    const uint4* x3 = (B > 3) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ci = lane; ci < n_chunks16; ci += 32) {
        const uint4 wv = w_row[ci];
        const uint8_t sb = s_row[ci >> 1];
        const float sc = (sb == 0u) ? 0.0f : __int_as_float(static_cast<int>(static_cast<uint32_t>(sb) << 23));

        const uint32_t h01 = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const uint32_t h23 = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.x >> 16));
        const uint32_t h45 = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const uint32_t h67 = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.y >> 16));
        const uint32_t h89 = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const uint32_t hab = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.z >> 16));
        const uint32_t hcd = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const uint32_t hef = nc_e4m3x2_to_f16x2(static_cast<uint16_t>(wv.w >> 16));

        const float w0 = nc_f16_to_f32(h01 & 0xFFFFu) * sc, w1 = nc_f16_to_f32(h01 >> 16) * sc;
        const float w2 = nc_f16_to_f32(h23 & 0xFFFFu) * sc, w3 = nc_f16_to_f32(h23 >> 16) * sc;
        const float w4 = nc_f16_to_f32(h45 & 0xFFFFu) * sc, w5 = nc_f16_to_f32(h45 >> 16) * sc;
        const float w6 = nc_f16_to_f32(h67 & 0xFFFFu) * sc, w7 = nc_f16_to_f32(h67 >> 16) * sc;
        const float w8 = nc_f16_to_f32(h89 & 0xFFFFu) * sc, w9 = nc_f16_to_f32(h89 >> 16) * sc;
        const float w10 = nc_f16_to_f32(hab & 0xFFFFu) * sc, w11 = nc_f16_to_f32(hab >> 16) * sc;
        const float w12 = nc_f16_to_f32(hcd & 0xFFFFu) * sc, w13 = nc_f16_to_f32(hcd >> 16) * sc;
        const float w14 = nc_f16_to_f32(hef & 0xFFFFu) * sc, w15 = nc_f16_to_f32(hef >> 16) * sc;

        auto dot16 = [&](const uint4& xa, const uint4& xb, float acc) {
            acc = fmaf(w0,  __int_as_float(static_cast<int>(xa.x << 16)),         acc);
            acc = fmaf(w1,  __int_as_float(static_cast<int>(xa.x & 0xFFFF0000u)), acc);
            acc = fmaf(w2,  __int_as_float(static_cast<int>(xa.y << 16)),         acc);
            acc = fmaf(w3,  __int_as_float(static_cast<int>(xa.y & 0xFFFF0000u)), acc);
            acc = fmaf(w4,  __int_as_float(static_cast<int>(xa.z << 16)),         acc);
            acc = fmaf(w5,  __int_as_float(static_cast<int>(xa.z & 0xFFFF0000u)), acc);
            acc = fmaf(w6,  __int_as_float(static_cast<int>(xa.w << 16)),         acc);
            acc = fmaf(w7,  __int_as_float(static_cast<int>(xa.w & 0xFFFF0000u)), acc);
            acc = fmaf(w8,  __int_as_float(static_cast<int>(xb.x << 16)),         acc);
            acc = fmaf(w9,  __int_as_float(static_cast<int>(xb.x & 0xFFFF0000u)), acc);
            acc = fmaf(w10, __int_as_float(static_cast<int>(xb.y << 16)),         acc);
            acc = fmaf(w11, __int_as_float(static_cast<int>(xb.y & 0xFFFF0000u)), acc);
            acc = fmaf(w12, __int_as_float(static_cast<int>(xb.z << 16)),         acc);
            acc = fmaf(w13, __int_as_float(static_cast<int>(xb.z & 0xFFFF0000u)), acc);
            acc = fmaf(w14, __int_as_float(static_cast<int>(xb.w << 16)),         acc);
            acc = fmaf(w15, __int_as_float(static_cast<int>(xb.w & 0xFFFF0000u)), acc);
            return acc;
        };

        a0 = dot16(x0[ci * 2], x0[ci * 2 + 1], a0);
        if (B > 1) a1 = dot16(x1[ci * 2], x1[ci * 2 + 1], a1);
        if (B > 2) a2 = dot16(x2[ci * 2], x2[ci * 2 + 1], a2);
        if (B > 3) a3 = dot16(x3[ci * 2], x3[ci * 2 + 1], a3);
    }

    a0 = nc_warp_sum(a0);
    if (B > 1) a1 = nc_warp_sum(a1);
    if (B > 2) a2 = nc_warp_sum(a2);
    if (B > 3) a3 = nc_warp_sum(a3);

    if (lane == 0) {
        const float vals[4] = {a0, a1, a2, a3};
        for (int b = 0; b < B; ++b) {
            const uint64_t idx = static_cast<uint64_t>(b) * M + row;
            if (mode == 0) {
                reinterpret_cast<float*>(out)[idx] = vals[b];
            } else if (mode == 1) {
                reinterpret_cast<float*>(out)[idx] += vals[b];
            } else if (mode == 2) {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(vals[b]);
            } else {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(vals[b]));
            }
        }
    }
}

// High-Speed NVFP4 (`block_size = 16`, `E2M1` + `UE4M3` + per-row `scale2`) weight-sharing GEMV (`1 <= B <= 4`).
// cuBLASLt VEC16_UE4M3 128x4 swizzle offset (matches `mg_swizzle_sc_off` / Lean SSOT `mg_swizzle_offset_1236_ir`).
static __device__ __forceinline__ size_t nc_swizzle_sc_off(int r, int kb, int num_k4) {
    const int rt   = r >> 7;
    const int r_in = r & 127;
    return (static_cast<size_t>(rt) * num_k4 + (kb >> 2)) * 512
         + (r_in & 31) * 16 + (r_in >> 5) * 4 + (kb & 3);
}

// Fast exact INT8x4 -> FP16x4 via IEEE-754 FP16 magic constant (`1024 + (x^0x80) - 1152 = x`).
static __device__ __forceinline__ void nc_i8x4_to_f16x4(
    uint32_t u, uint32_t& h01, uint32_t& h23
) {
    const uint32_t ux = u ^ 0x80808080u;
    const uint32_t lo = __byte_perm(ux, 0x64006400u, 0x7150u);
    const uint32_t hi = __byte_perm(ux, 0x64006400u, 0x7352u);
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(lo), "r"(0x64806480u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(hi), "r"(0x64806480u));
}

extern "C" __global__ void nc_nvfp4_gemv_batch_wshare(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int B,
    int mode
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_cta + warp;

    __shared__ uint4 s_x[4 * 512]; // 32 KiB SMEM (< 64 KiB Blackwell cliff)
    const bool use_smem = (K <= 4096);
    const int n_vec8 = K >> 3;
    if (use_smem) {
        const int total_u4 = B * n_vec8;
        const uint4* x_src = reinterpret_cast<const uint4*>(X);
        for (int idx = tid; idx < total_u4; idx += blockDim.x) {
            const int tb = idx / n_vec8;
            const int tv = idx - tb * n_vec8;
            s_x[tb * 512 + tv] = nc_bf16_u4_to_f16_u4(x_src[idx]);
        }
        __syncthreads();
    }

    if (row >= M) return;

    const int n_sb = K >> 4;
    const int num_k4 = (n_sb + 3) >> 2;
    const uint2* w_row = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row) * (K >> 1));
    const float s2 = W_scale2[row];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (use_smem) {
        for (int sb = lane; sb < n_sb; sb += 32) {
            const uint2 wv = w_row[sb];
            const float sc = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row, sb, num_k4)]);
            a0 = fmaf(nc_dot16_e2m1_h2_f32(wv, s_x[sb * 2], s_x[sb * 2 + 1]), sc, a0);
            if (B > 1) a1 = fmaf(nc_dot16_e2m1_h2_f32(wv, s_x[512 + sb * 2], s_x[512 + sb * 2 + 1]), sc, a1);
            if (B > 2) a2 = fmaf(nc_dot16_e2m1_h2_f32(wv, s_x[1024 + sb * 2], s_x[1024 + sb * 2 + 1]), sc, a2);
            if (B > 3) a3 = fmaf(nc_dot16_e2m1_h2_f32(wv, s_x[1536 + sb * 2], s_x[1536 + sb * 2 + 1]), sc, a3);
        }
    } else {
        const uint4* x0 = reinterpret_cast<const uint4*>(X);
        const uint4* x1 = (B > 1) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(1) * K) : x0;
        const uint4* x2 = (B > 2) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(2) * K) : x0;
        const uint4* x3 = (B > 3) ? reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(3) * K) : x0;
        for (int sb = lane; sb < n_sb; sb += 32) {
            const uint2 wv = w_row[sb];
            const float sc = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row, sb, num_k4)]);
            a0 = fmaf(nc_dot16_e2m1_h2_f32(wv, nc_bf16_u4_to_f16_u4(x0[sb * 2]), nc_bf16_u4_to_f16_u4(x0[sb * 2 + 1])), sc, a0);
            if (B > 1) a1 = fmaf(nc_dot16_e2m1_h2_f32(wv, nc_bf16_u4_to_f16_u4(x1[sb * 2]), nc_bf16_u4_to_f16_u4(x1[sb * 2 + 1])), sc, a1);
            if (B > 2) a2 = fmaf(nc_dot16_e2m1_h2_f32(wv, nc_bf16_u4_to_f16_u4(x2[sb * 2]), nc_bf16_u4_to_f16_u4(x2[sb * 2 + 1])), sc, a2);
            if (B > 3) a3 = fmaf(nc_dot16_e2m1_h2_f32(wv, nc_bf16_u4_to_f16_u4(x3[sb * 2]), nc_bf16_u4_to_f16_u4(x3[sb * 2 + 1])), sc, a3);
        }
    }

    a0 = nc_warp_sum(a0) * s2;
    if (B > 1) a1 = nc_warp_sum(a1) * s2;
    if (B > 2) a2 = nc_warp_sum(a2) * s2;
    if (B > 3) a3 = nc_warp_sum(a3) * s2;

    if (lane == 0) {
        const float vals[4] = {a0, a1, a2, a3};
        for (int b = 0; b < B; ++b) {
            const uint64_t idx = static_cast<uint64_t>(b) * M + row;
            if (mode == 0) {
                reinterpret_cast<float*>(out)[idx] = vals[b];
            } else if (mode == 1) {
                reinterpret_cast<float*>(out)[idx] += vals[b];
            } else if (mode == 2) {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(vals[b]);
            } else {
                reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(vals[b]));
            }
        }
    }
}

// 2-Row Register-Sharing NVFP4 GEMV (`B = 1` decode / MTP draft, `M % 16 == 0`, `K <= 4096`).
extern "C" __global__ void nc_nvfp4_gemv_2r(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int mode
) {
    const int tid = threadIdx.x; // 0..255 (8 warps = 16 output rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;

    __shared__ uint4 s_x[512]; // 8 KiB SMEM (supports K <= 4096)
    const int n_vec8 = K >> 3;
    const uint4* x_src = reinterpret_cast<const uint4*>(X);
    for (int idx = tid; idx < n_vec8; idx += 256) {
        s_x[idx] = nc_bf16_u4_to_f16_u4(x_src[idx]);
    }
    __syncthreads();

    if (row0 >= M) return;

    const int n_sb = K >> 4;
    const int num_k4 = (n_sb + 3) >> 2;
    const uint2* w0 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * (K >> 1));
    const uint2* w1 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0 + 1) * (K >> 1));

    float a0 = 0.0f, a1 = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const uint4 x0 = s_x[sb * 2];
        const uint4 x1 = s_x[sb * 2 + 1];
        a0 = fmaf(nc_dot16_e2m1_h2_f32(w0[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0, sb, num_k4)]), a0);
        a1 = fmaf(nc_dot16_e2m1_h2_f32(w1[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0 + 1, sb, num_k4)]), a1);
    }

    a0 = nc_warp_sum(a0) * W_scale2[row0];
    a1 = nc_warp_sum(a1) * W_scale2[row0 + 1];

    if (lane == 0) {
        if (mode == 0) {
            float* o = reinterpret_cast<float*>(out);
            o[row0]     = a0;
            o[row0 + 1] = a1;
        } else if (mode == 1) {
            float* o = reinterpret_cast<float*>(out);
            o[row0]     += a0;
            o[row0 + 1] += a1;
        } else if (mode == 2) {
            uint16_t* o = reinterpret_cast<uint16_t*>(out);
            o[row0]     = nc_f32_to_bf16_rn(a0);
            o[row0 + 1] = nc_f32_to_bf16_rn(a1);
        } else {
            uint16_t* o = reinterpret_cast<uint16_t*>(out);
            o[row0]     = nc_f32_to_bf16_rn(nc_clamped_relu2_16(a0));
            o[row0 + 1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(a1));
        }
    }
}

// Issue #1406: Grammar-mask-aware 2-Row NVFP4 LM Head GEMV (`B = 1`, `mode = 0` FP32, `M % 16 == 0`, `K <= 4096`).
// Each CTA covers 16 output rows (`[16*cta .. 16*cta+15]`) mapped to halfword `h` of `allow_words[cta >> 1]`.
// - CTA-uniform early exit BEFORE loading `s_x` or `__syncthreads()` when `h == 0` (all 16 rows forbidden).
// - Warp-uniform early exit AFTER `__syncthreads()` when `((h >> (2*warp)) & 3) == 0` (both rows forbidden).
// - Active warps execute the EXACT same FP32 FMA & warp-sum order as `nc_nvfp4_gemv_2r` (0-ULP on every allowed row).
// - Forbidden rows are untouched and never read by `#1381` `nc_grammar_masked_argmax_stage1`.
// - `force_all_warps != 0` runs all warps as an A/B diagnostic control isolating short-circuit loss vs warp-skip gain.
extern "C" __global__ void nc_nvfp4_gemv_2r_masked(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ allow_words,
    float* __restrict__ out,
    int M,
    int K,
    int force_all_warps
) {
    const uint32_t cta = blockIdx.x;
    const uint32_t word = allow_words[cta >> 1];
    const uint32_t h = (word >> ((cta & 1u) << 4)) & 0xFFFFu;
    if (!force_all_warps && h == 0u) return;

    const int tid = threadIdx.x; // 0..255 (8 warps = 16 output rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(cta) * 8 + warp) * 2;

    __shared__ uint4 s_x[512]; // 8 KiB SMEM (supports K <= 4096)
    const int n_vec8 = K >> 3;
    const uint4* x_src = reinterpret_cast<const uint4*>(X);
    for (int idx = tid; idx < n_vec8; idx += 256) {
        s_x[idx] = nc_bf16_u4_to_f16_u4(x_src[idx]);
    }
    __syncthreads();

    if (row0 >= M) return;
    if (!force_all_warps && (((h >> (warp << 1)) & 3u) == 0u)) return;

    const int n_sb = K >> 4;
    const int num_k4 = (n_sb + 3) >> 2;
    const uint2* w0 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * (K >> 1));
    const uint2* w1 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0 + 1) * (K >> 1));

    float a0 = 0.0f, a1 = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const uint4 x0 = s_x[sb * 2];
        const uint4 x1 = s_x[sb * 2 + 1];
        a0 = fmaf(nc_dot16_e2m1_h2_f32(w0[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0, sb, num_k4)]), a0);
        a1 = fmaf(nc_dot16_e2m1_h2_f32(w1[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0 + 1, sb, num_k4)]), a1);
    }

    a0 = nc_warp_sum(a0) * W_scale2[row0];
    a1 = nc_warp_sum(a1) * W_scale2[row0 + 1];

    if (lane == 0) {
        out[row0]     = a0;
        out[row0 + 1] = a1;
    }
}

// Issue #1422: 128 B by-value packed non-empty 16-row sparse-tile table (`T <= 32` tiles).
// Each `packed[i]` stores `(tile_id << 16) | h16`, where `tile_id in 0..16383` and `h16 != 0`.
struct NcSparseTileArg1422 {
    uint32_t packed[32];
};

// Exact `#1381` FTZ-immune FP32 -> packed `uint64_t` sortable rank key:
// - `-0.0` normalizes to `+0.0` (`0x00000000`)
// - `NaN` (`(u & 0x7FFFFFFF) > 0x7F800000`) and `-Inf` (`0xFF800000`) -> key `0` (excluded)
// - finite negative -> `rank = ~u` (`0x00800000..=0x7FFFFFFE`)
// - non-negative (incl. `+0.0`, subnormals, `+Inf`) -> `rank = u | 0x80000000`
// - lower 32 bits store `~row_id` so exact ties deterministically prefer the smaller vocab ID.
__device__ __forceinline__ uint64_t nc_grammar_f32_to_u64_key_1422(float val, uint32_t row_id) {
    return leansonic::common::pack_masked_rank_key_u64(val, row_id);
}

// Issue #1422: Single-kernel fused sparse-tile NVFP4 2-row GEMV + FTZ-immune `u64` rank-key argmax.
// - Launched with `grid.x = T` (`1 <= T <= 32`) and `blockDim.x = 256` (`8` warps = `16` rows/CTA).
// - Uses `const __grid_constant__ NcSparseTileArg1422 tiles` (`128 B` in constant bank, `0` local copies).
// - NO early warp return: all 8 warps write their partial `uint64_t` key into SMEM before `__syncthreads()`.
// - Active warps execute the EXACT same FP32 FMA, warp-sum, and `W_scale2` rounding order as
//   `nc_nvfp4_gemv_2r` / `nc_nvfp4_gemv_2r_masked` (`0-ULP` FP32 raw-bit identity on every allowed row).
// - Production passes `debug_logits_out = nullptr` (`logits_f32` untouched, `logits_valid = false`).
extern "C" __global__ void nc_nvfp4_gemv_2r_sparse_tile_argmax_1422(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    const __grid_constant__ NcSparseTileArg1422 tiles,
    uint64_t* __restrict__ out_tile_keys,
    float* __restrict__ debug_logits_out,
    int M,
    int K
) {
    const uint32_t entry = tiles.packed[blockIdx.x];
    const uint32_t tile_id = entry >> 16;
    const uint32_t h16 = entry & 0xFFFFu;

    const int tid = threadIdx.x; // 0..255 (8 warps = 16 output rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(tile_id) * 8 + warp) * 2;

    __shared__ uint4 s_x[512]; // 8 KiB SMEM (supports K <= 4096)
    __shared__ uint64_t s_warp_keys[8];
    const int n_vec8 = K >> 3;
    const uint4* x_src = reinterpret_cast<const uint4*>(X);
    for (int idx = tid; idx < n_vec8; idx += 256) {
        s_x[idx] = nc_bf16_u4_to_f16_u4(x_src[idx]);
    }
    __syncthreads();

    const uint32_t pair_bits = (h16 >> (warp << 1)) & 3u;
    uint64_t warp_key = 0ULL;
    if (pair_bits != 0u && row0 + 1 < M) {
        const int n_sb = K >> 4;
        const int num_k4 = (n_sb + 3) >> 2;
        const uint2* w0 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * (K >> 1));
        const uint2* w1 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0 + 1) * (K >> 1));

        float a0 = 0.0f, a1 = 0.0f;
        for (int sb = lane; sb < n_sb; sb += 32) {
            const uint4 x0 = s_x[sb * 2];
            const uint4 x1 = s_x[sb * 2 + 1];
            a0 = fmaf(nc_dot16_e2m1_h2_f32(w0[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0, sb, num_k4)]), a0);
            a1 = fmaf(nc_dot16_e2m1_h2_f32(w1[sb], x0, x1), nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0 + 1, sb, num_k4)]), a1);
        }

        a0 = nc_warp_sum(a0) * W_scale2[row0];
        a1 = nc_warp_sum(a1) * W_scale2[row0 + 1];

        if (lane == 0) {
            if (debug_logits_out != nullptr) {
                debug_logits_out[row0]     = a0;
                debug_logits_out[row0 + 1] = a1;
            }
            if ((pair_bits & 1u) != 0u) {
                const uint64_t k0 = nc_grammar_f32_to_u64_key_1422(a0, static_cast<uint32_t>(row0));
                if (k0 > warp_key) warp_key = k0;
            }
            if ((pair_bits & 2u) != 0u) {
                const uint64_t k1 = nc_grammar_f32_to_u64_key_1422(a1, static_cast<uint32_t>(row0 + 1));
                if (k1 > warp_key) warp_key = k1;
            }
        }
    }

    if (lane == 0) {
        s_warp_keys[warp] = warp_key;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t best = s_warp_keys[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_warp_keys[w] > best) best = s_warp_keys[w];
        }
        out_tile_keys[blockIdx.x] = best;
    }
}

// Compute top1/top2 confidence margin alongside `argmax_stage2` (for Adaptive MTP Draft Depth `1..3`).
extern "C" __global__ void nc_argmax_stage2_margin(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_ids,
    uint32_t* __restrict__ out_tok_id,
    float* __restrict__ out_margin_f32,
    int n_blocks
) {
    const int tid = threadIdx.x;
    const float v = (tid < n_blocks) ? block_vals[tid] : -1.0e30f;
    const uint32_t id = (tid < n_blocks) ? block_ids[tid] : 0xFFFFFFFFu;

    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[tid] = v;
    si[tid] = id;
    __syncthreads();

    if (tid == 0) {
        float b1 = -1.0e30f, b2 = -1.0e30f;
        uint32_t i1 = 0xFFFFFFFFu;
        for (int k = 0; k < n_blocks; ++k) {
            const float x = sv[k];
            const uint32_t ix = si[k];
            if (x > b1 || (x == b1 && ix < i1)) {
                b2 = b1;
                b1 = x;
                i1 = ix;
            } else if (x > b2) {
                b2 = x;
            }
        }
        *out_tok_id = i1;
        *out_margin_f32 = b1 - b2;
    }
}

// Dequantize MXFP8 `[M, K]` -> BF16 `[M, K]` into scratch for wide prefill cuBLASLt GEMM (`B >= 8`).
extern "C" __global__ void nc_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    uint16_t* __restrict__ out_bf16,
    int M,
    int K
) {
    const uint64_t idx = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    const uint64_t total = static_cast<uint64_t>(M) * K;
    if (idx >= total) return;
    const uint64_t row = idx / K;
    const uint64_t col = idx - row * K;
    const uint8_t sb = W_scale[row * (K >> 5) + (col >> 5)];
    const float sc = (sb == 0u) ? 0.0f : __int_as_float(static_cast<int>(static_cast<uint32_t>(sb) << 23));
    const uint16_t w2 = *reinterpret_cast<const uint16_t*>(W_data + idx);
    const uint32_t h2 = nc_e4m3x2_to_f16x2(w2);
    out_bf16[idx]     = nc_f32_to_bf16_rn(nc_f16_to_f32(h2 & 0xFFFFu) * sc);
    out_bf16[idx + 1] = nc_f32_to_bf16_rn(nc_f16_to_f32(h2 >> 16) * sc);
}

// Dequantize NVFP4 `[M, K]` -> BF16 `[M, K]` into scratch for wide prefill cuBLASLt GEMM (`B >= 8`, Stage 2 bridge before Stage 4 native mxf4nvf4 TC!).
extern "C" __global__ void nc_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    uint16_t* __restrict__ out_bf16,
    int M,
    int K
) {
    const uint64_t pair_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_pairs = (static_cast<uint64_t>(M) * K) >> 1;
    if (pair_idx >= total_pairs) return;
    const uint64_t row = pair_idx / (K >> 1);
    const uint64_t col = (pair_idx - row * (K >> 1)) << 1;
    const uint8_t b = W_data[pair_idx];
    const int num_k4 = ((K >> 4) + 3) >> 2;
    const float sc = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(static_cast<int>(row), static_cast<int>(col >> 4), num_k4)]) * W_scale2[row];
    const uint32_t h2 = nc_e2m1x2_to_f16x2(static_cast<uint32_t>(b));
    out_bf16[pair_idx * 2]     = nc_f32_to_bf16_rn(nc_f16_to_f32(h2 & 0xFFFFu) * sc);
    out_bf16[pair_idx * 2 + 1] = nc_f32_to_bf16_rn(nc_f16_to_f32(h2 >> 16) * sc);
}

// ============================================================================
// 10. Stage 3 Kernels: 2-Row Dynamic-SMEM NVFP4 Batch GEMV & Deduplicated Verify MoE
// ============================================================================

// 2-Row Register-Sharing Dynamic-SMEM NVFP4 Batch GEMV (`2 <= B <= 4`, `M % 16 == 0`, `K <= 4096`).
// Dynamic SMEM (`B * K * 2` bytes = 12-24 KiB) avoids the 32 KiB static SMEM occupancy cliff AND
// doubles weight MLP (`2` rows/warp = `16` rows/CTA -> ~800+ GB/s on RTX PRO 4500 GDDR7!).
extern "C" __global__ void nc_nvfp4_gemv_batch_2r(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int B,
    int mode
) {
    extern __shared__ uint4 s_x[]; // [B, K/8] FP16
    const int tid = threadIdx.x;   // 0..255 (8 warps = 16 output rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;

    const int n_vec8 = K >> 3;
    const int total_u4 = B * n_vec8;
    const uint4* x_src = reinterpret_cast<const uint4*>(X);
    for (int idx = tid; idx < total_u4; idx += 256) {
        s_x[idx] = nc_bf16_u4_to_f16_u4(x_src[idx]);
    }
    __syncthreads();

    if (row0 >= M) return;

    const int n_sb = K >> 4;
    const int num_k4 = (n_sb + 3) >> 2;
    const uint2* w0 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * (K >> 1));
    const uint2* w1 = reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0 + 1) * (K >> 1));

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    for (int sb = lane; sb < n_sb; sb += 32) {
        const uint2 wv0 = w0[sb];
        const uint2 wv1 = w1[sb];
        const float sc0 = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0, sb, num_k4)]);
        const float sc1 = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0 + 1, sb, num_k4)]);
        {
            const uint4 x0 = s_x[sb * 2];
            const uint4 x1 = s_x[sb * 2 + 1];
            a0_0 = fmaf(nc_dot16_e2m1_h2_f32(wv0, x0, x1), sc0, a0_0);
            a1_0 = fmaf(nc_dot16_e2m1_h2_f32(wv1, x0, x1), sc1, a1_0);
        }
        {
            const uint4 x0 = s_x[n_vec8 + sb * 2];
            const uint4 x1 = s_x[n_vec8 + sb * 2 + 1];
            a0_1 = fmaf(nc_dot16_e2m1_h2_f32(wv0, x0, x1), sc0, a0_1);
            a1_1 = fmaf(nc_dot16_e2m1_h2_f32(wv1, x0, x1), sc1, a1_1);
        }
        if (B > 2) {
            const uint4 x0 = s_x[2 * n_vec8 + sb * 2];
            const uint4 x1 = s_x[2 * n_vec8 + sb * 2 + 1];
            a0_2 = fmaf(nc_dot16_e2m1_h2_f32(wv0, x0, x1), sc0, a0_2);
            a1_2 = fmaf(nc_dot16_e2m1_h2_f32(wv1, x0, x1), sc1, a1_2);
        }
        if (B > 3) {
            const uint4 x0 = s_x[3 * n_vec8 + sb * 2];
            const uint4 x1 = s_x[3 * n_vec8 + sb * 2 + 1];
            a0_3 = fmaf(nc_dot16_e2m1_h2_f32(wv0, x0, x1), sc0, a0_3);
            a1_3 = fmaf(nc_dot16_e2m1_h2_f32(wv1, x0, x1), sc1, a1_3);
        }
    }

    const float s2_0 = W_scale2[row0];
    const float s2_1 = W_scale2[row0 + 1];
    a0_0 = nc_warp_sum(a0_0) * s2_0; a1_0 = nc_warp_sum(a1_0) * s2_1;
    a0_1 = nc_warp_sum(a0_1) * s2_0; a1_1 = nc_warp_sum(a1_1) * s2_1;
    if (B > 2) { a0_2 = nc_warp_sum(a0_2) * s2_0; a1_2 = nc_warp_sum(a1_2) * s2_1; }
    if (B > 3) { a0_3 = nc_warp_sum(a0_3) * s2_0; a1_3 = nc_warp_sum(a1_3) * s2_1; }

    if (lane == 0) {
        const float v0[4] = {a0_0, a0_1, a0_2, a0_3};
        const float v1[4] = {a1_0, a1_1, a1_2, a1_3};
        for (int b = 0; b < B; ++b) {
            const uint64_t idx = static_cast<uint64_t>(b) * M + row0;
            if (mode == 0) {
                float* o = reinterpret_cast<float*>(out);
                o[idx]     = v0[b];
                o[idx + 1] = v1[b];
            } else if (mode == 1) {
                float* o = reinterpret_cast<float*>(out);
                o[idx]     += v0[b];
                o[idx + 1] += v1[b];
            } else if (mode == 2) {
                uint16_t* o = reinterpret_cast<uint16_t*>(out);
                o[idx]     = nc_f32_to_bf16_rn(v0[b]);
                o[idx + 1] = nc_f32_to_bf16_rn(v1[b]);
            } else {
                uint16_t* o = reinterpret_cast<uint16_t*>(out);
                o[idx]     = nc_f32_to_bf16_rn(nc_clamped_relu2_16(v0[b]));
                o[idx + 1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(v1[b]));
            }
        }
    }
}

// Issue #1344: 8-Token K-Split NVFP4 LM Head (`M=262144`, `K=3072`, `B=8`, `mode=0`).
// Splits `K=3072` into two `K_half=1536` phases reusing `8 * 1536 * 2 = 24 KiB` dynamic SMEM
// (identical to `B=4`!) while halving NVFP4 weight bandwidth (16,384 CTAs, 2 vocab rows/warp).
// Preserves exact 6-superblock `sb` visit order (`lane, lane+32, ..., lane+160`), `fmaf`, `warp_sum`,
// and `scale2` multiplication for `0-ULP` bit-exactness against `nc_nvfp4_gemv_batch_2r`.
template <bool USE_XOR>
__device__ __forceinline__ void nc_nvfp4_gemv_lmhead_8r_ksplit_impl(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    float* __restrict__ out,
    int M
) {
    extern __shared__ uint4 s_x[]; // [8, 192] uint4 FP16 = 24,576 B (24 KiB)
    constexpr int kHalfU4 = leansonic::verified::kNcHalfU4_1501;   // 1536 / 8
    constexpr int kFullU4 = leansonic::verified::kNcFullU4_1501;   // 3072 / 8
    constexpr int kNumK4 = leansonic::verified::kNcNumK4_1501;     // (3072 / 16) / 4 = 192 / 4

    const int tid = threadIdx.x;   // 0..255 (8 warps = 16 vocab rows/CTA)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const bool active = (row0 < M);

    const uint4* x_src = reinterpret_cast<const uint4*>(X);
    const uint2* w0 = active
        ? reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * 1536u)
        : nullptr;
    const uint2* w1 = active
        ? reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0 + 1) * 1536u)
        : nullptr;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        // Cooperative load of 8 * 192 = 1536 uint4 (6 uint4/thread) -> 24 KiB SMEM.
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            const int idx = tid + c * 256;
            const int r = idx / kHalfU4;
            const int v = idx - r * kHalfU4;
            const int sv = USE_XOR ? (v ^ ((v >> 3) & 1)) : v;
            s_x[r * kHalfU4 + sv] = nc_bf16_u4_to_f16_u4(x_src[r * kFullU4 + p * kHalfU4 + v]);
        }
        __syncthreads();

        if (active) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int local_sb = lane + 32 * j;
                const int sb = 96 * p + local_sb;
                const uint2 wv0 = w0[sb];
                const uint2 wv1 = w1[sb];
                const float sc0 = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0, sb, kNumK4)]);
                const float sc1 = nc_ue4m3_to_f32(W_scale[nc_swizzle_sc_off(row0 + 1, sb, kNumK4)]);
                const int v0 = local_sb * 2;
                const int v1 = v0 + 1;
                const int sv0 = USE_XOR ? (v0 ^ ((v0 >> 3) & 1)) : v0;
                const int sv1 = USE_XOR ? (v1 ^ ((v1 >> 3) & 1)) : v1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint4 x0 = s_x[r * kHalfU4 + sv0];
                    const uint4 x1 = s_x[r * kHalfU4 + sv1];
                    a0[r] = fmaf(nc_dot16_e2m1_h2_f32(wv0, x0, x1), sc0, a0[r]);
                    a1[r] = fmaf(nc_dot16_e2m1_h2_f32(wv1, x0, x1), sc1, a1[r]);
                }
            }
        }
        if (p == 0) {
            __syncthreads();
        }
    }

    if (!active) return;

    const float s2_0 = W_scale2[row0];
    const float s2_1 = W_scale2[row0 + 1];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        a0[r] = nc_warp_sum(a0[r]) * s2_0;
        a1[r] = nc_warp_sum(a1[r]) * s2_1;
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint64_t idx = static_cast<uint64_t>(r) * M + row0;
            out[idx]     = a0[r];
            out[idx + 1] = a1[r];
        }
    }
}

extern "C" __global__ void nc_nvfp4_gemv_lmhead_8r_ksplit(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    float* __restrict__ out,
    int M
) {
    nc_nvfp4_gemv_lmhead_8r_ksplit_impl<false>(W_data, W_scale, W_scale2, X, out, M);
}

extern "C" __global__ void nc_nvfp4_gemv_lmhead_8r_ksplit_xor(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    float* __restrict__ out,
    int M
) {
    nc_nvfp4_gemv_lmhead_8r_ksplit_impl<true>(W_data, W_scale, W_scale2, X, out, M);
}

// GPU-side Expert Deduplication for `2 <= B <= 4` speculative verify (1 CTA of 64 threads, < 2 us!).
// Deduplicates `slot_ids[B * 10]` (skipping `< 0` CPU-offloaded slots!) into static-size `[B * 10]`
// Fast 1-warp `__shared__` GPU-Side Deduplication for Multi-Token Verify MoE (`B = 1..4`).
// Zero local stack frame (eliminates 480 B local-memory bottleneck, ~1.5 us vs 12.9 us!).
extern "C" __global__ void nc_moe_group_dedup_b(
    const int* __restrict__ slot_ids,       // [B * 10] I32 (slot or expert id; < 0 skipped)
    int* __restrict__ uniq_ids,             // [B * 10] I32 (-1 for unused tail)
    uint32_t* __restrict__ uniq_tok_mask,   // [B * 10] bitmask of tokens b in 0..B-1
    uint32_t* __restrict__ uniq_tok_slots,  // [B * 10] 4 packed bytes: slot in 0..9 for each token b
    int B
) {
    const int lane = threadIdx.x;
    const int n = B * kNcMoeTopK; // <= 40
    __shared__ int s_in[40];
    __shared__ int s_ids[40];
    __shared__ uint32_t s_masks[40];
    __shared__ uint32_t s_slots[40];
    __shared__ int s_ucnt;

    if (lane < n) s_in[lane] = slot_ids[lane];
    if (lane + 32 < n) s_in[lane + 32] = slot_ids[lane + 32];
    __syncwarp();

    if (lane == 0) {
        int u_cnt = 0;
        for (int i = 0; i < n; ++i) {
            const int eid = s_in[i];
            if (eid < 0) continue;
            const int b = i / kNcMoeTopK;
            const int s = i - b * kNcMoeTopK;
            int found = -1;
            for (int u = 0; u < u_cnt; ++u) {
                if (s_ids[u] == eid) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = u_cnt++;
                s_ids[found] = eid;
                s_masks[found] = 0u;
                s_slots[found] = 0u;
            }
            s_masks[found] |= (1u << b);
            s_slots[found] |= (static_cast<uint32_t>(s) << (b * 8));
        }
        s_ucnt = u_cnt;
    }
    __syncwarp();

    const int u_cnt = s_ucnt;
    if (lane < n) {
        uniq_ids[lane]       = (lane < u_cnt) ? s_ids[lane] : -1;
        uniq_tok_mask[lane]  = (lane < u_cnt) ? s_masks[lane] : 0u;
        uniq_tok_slots[lane] = (lane < u_cnt) ? s_slots[lane] : 0u;
    }
    if (lane + 32 < n) {
        const int idx = lane + 32;
        uniq_ids[idx]       = (idx < u_cnt) ? s_ids[idx] : -1;
        uniq_tok_mask[idx]  = (idx < u_cnt) ? s_masks[idx] : 0u;
        uniq_tok_slots[idx] = (idx < u_cnt) ? s_slots[idx] : 0u;
    }
}

// Deduplicated NVFP4 MoE W1 (`grid = (512, B * 10)`, `block = 128`).
// Reads `W1[eid]` ONCE from GDDR7 and computes all `1..4` tokens routed to `eid` (`0-ULP` identical!).
extern "C" __global__ void nc_moe_nvfp4_w1_dedup_b(
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const float* __restrict__ w1_scale2,
    const float* __restrict__ gate_down_f32, // [B, 1280] F32
    const int* __restrict__ uniq_ids,        // [B * 10]
    const uint32_t* __restrict__ uniq_mask,  // [B * 10]
    const uint32_t* __restrict__ uniq_slots, // [B * 10]
    uint16_t* __restrict__ mid_f16           // [B, 10, 4096] FP16
) {
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t mask = uniq_mask[u];
    const uint32_t packed_slots = uniq_slots[u];
    int active_b[4];
    int active_s[4];
    int k_act = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (mask & (1u << b)) {
            active_b[k_act] = b;
            active_s[k_act] = static_cast<int>((packed_slots >> (b * 8)) & 0xFFu);
            ++k_act;
        }
    }

    const int tid = threadIdx.x; // 0..127
    const int hw = tid >> 4;     // 0..7
    const int lane = tid & 15;   // 0..15
    const int row = blockIdx.x * 8 + hw;

    // Load X_f32 [k_act, 768] -> FP16 in SMEM (at most 4 * 1536 B = 6 KiB!)
    __shared__ uint16_t s_x_h[4][kNcMoeLatentDim];
    for (int k = 0; k < k_act; ++k) {
        const float* x_f32 = gate_down_f32 + static_cast<size_t>(active_b[k]) * 1280 + kNcMoeExperts;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int idx = i * 128 + tid;
            s_x_h[k][idx] = nc_f32_to_f16_rn(x_f32[idx]);
        }
    }
    __syncthreads();

    if (row >= kNcMoeHiddenDim) return;

    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + row;
    const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + row_idx * 384);
    const uint8_t* s_row = w1_scale + row_idx * 24;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int sb = it * 16 + lane;
        const uint2 wv = w_row[sb];
        const float sc = nc_ue4m3_to_f32(s_row[sb >> 1]);
        for (int k = 0; k < k_act; ++k) {
            const uint4* sx = reinterpret_cast<const uint4*>(s_x_h[k]);
            acc[k] = fmaf(nc_dot16_e2m1_h2_f32(wv, sx[sb * 2], sx[sb * 2 + 1]), sc, acc[k]);
        }
    }
    const float s2 = w1_scale2[eid];
    for (int k = 0; k < k_act; ++k) {
        const float sum = nc_halfwarp_sum(acc[k]);
        if (lane == 0) {
            const float z = sum * s2;
            mid_f16[(static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim + row] =
                nc_f32_to_f16_rn(nc_clamped_relu2_16(z));
        }
    }
}

// Deduplicated NVFP4 MoE W2 (`grid = (96, B * 10)`, `block = 256`).
// Reads `W2[eid]` ONCE from GDDR7 for all `1..4` tokens routed to `eid` (`0-ULP` identical!).
extern "C" __global__ void nc_moe_nvfp4_w2_dedup_b(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    const uint16_t* __restrict__ mid_f16,    // [B, 10, 4096] FP16
    const int* __restrict__ uniq_ids,        // [B * 10]
    const uint32_t* __restrict__ uniq_mask,  // [B * 10]
    const uint32_t* __restrict__ uniq_slots, // [B * 10]
    const float* __restrict__ top_weights,   // [B, 10]
    float* __restrict__ part_f32             // [B, 10, 768] F32
) {
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t mask = uniq_mask[u];
    const uint32_t packed_slots = uniq_slots[u];
    int active_b[4];
    int active_s[4];
    int k_act = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (mask & (1u << b)) {
            active_b[k_act] = b;
            active_s[k_act] = static_cast<int>((packed_slots >> (b * 8)) & 0xFFu);
            ++k_act;
        }
    }

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    // Dynamic SMEM (`B * 8192` bytes: 8 KiB for B=1, 24 KiB for B=3, 32 KiB for B=4) for higher occupancy!
    extern __shared__ uint4 s_mid_dyn[];
    for (int k = 0; k < k_act; ++k) {
        const uint4* mid_src = reinterpret_cast<const uint4*>(
            mid_f16 + (static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim);
        uint4* dst_s = s_mid_dyn + k * 512;
        dst_s[tid]       = mid_src[tid];
        dst_s[tid + 256] = mid_src[tid + 256];
    }
    __syncthreads();

    if (row >= kNcMoeLatentDim) return;

    const uint64_t row_idx = static_cast<uint64_t>(eid) * kNcMoeLatentDim + row;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_data + row_idx * 2048);
    const uint8_t* s_row = w2_scale + row_idx * 128;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = bi * 32 + lane;
        const uint4 wv = w_row[blk];
        const uint2 w_lo = make_uint2(wv.x, wv.y);
        const uint2 w_hi = make_uint2(wv.z, wv.w);
        const float sc = nc_ue4m3_to_f32(s_row[blk]);
        for (int k = 0; k < k_act; ++k) {
            const uint4* sm_k = s_mid_dyn + k * 512;
            const float d0 = nc_dot16_e2m1_h2_f32(w_lo, sm_k[blk * 4 + 0], sm_k[blk * 4 + 1]);
            const float d1 = nc_dot16_e2m1_h2_f32(w_hi, sm_k[blk * 4 + 2], sm_k[blk * 4 + 3]);
            acc[k] = fmaf(d0 + d1, sc, acc[k]);
        }
    }
    const float s2 = w2_scale2[eid];
    for (int k = 0; k < k_act; ++k) {
        const float sum = nc_warp_sum(acc[k]);
        if (lane == 0) {
            const int b = active_b[k];
            const int s = active_s[k];
            part_f32[(static_cast<size_t>(b) * kNcMoeTopK + s) * kNcMoeLatentDim + row] =
                sum * (top_weights[b * kNcMoeTopK + s] * s2);
        }
    }
}

// Hybrid Top-10 Reduce + Optional CPU Cold-Expert Accumulator + RMSNorm(768) (`grid = B`, `block = 256`).
// Skips any slot with `slot_ids[b*10 + slot] < 0` (handled on CPU) and adds `cpu_accum[b, d]`!
extern "C" __global__ void nc_moe_w2_reduce_rmsnorm_768_hybrid_batch(
    const float* __restrict__ part_f32,   // [B, 10, 768] F32
    const int* __restrict__ slot_ids,     // [B, 10] I32 (nullable; < 0 skipped)
    const float* __restrict__ cpu_accum,  // [B, 768] F32 (nullable; zero-copy PinnedHostBuf!)
    const uint16_t* __restrict__ norm_w,  // [768] BF16
    uint16_t* __restrict__ dst_bf16,      // [B, 768] BF16
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* base = part_f32 + static_cast<size_t>(b) * kNcMoeTopK * kNcMoeLatentDim;
    float v0 = (cpu_accum != nullptr) ? cpu_accum[b * kNcMoeLatentDim + tid] : 0.0f;
    float v1 = (cpu_accum != nullptr) ? cpu_accum[b * kNcMoeLatentDim + tid + 256] : 0.0f;
    float v2 = (cpu_accum != nullptr) ? cpu_accum[b * kNcMoeLatentDim + tid + 512] : 0.0f;
    #pragma unroll
    for (int slot = 0; slot < kNcMoeTopK; ++slot) {
        if (slot_ids != nullptr && slot_ids[b * kNcMoeTopK + slot] < 0) continue;
        const float* p = base + slot * kNcMoeLatentDim;
        v0 += p[tid];
        v1 += p[tid + 256];
        v2 += p[tid + 512];
    }
    float sq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / 768.0f) + eps);
    uint16_t* dst = dst_bf16 + static_cast<size_t>(b) * kNcMoeLatentDim;
    dst[tid]       = nc_f32_to_bf16_rn(v0 * inv * nc_bf16_to_f32(norm_w[tid]));
    dst[tid + 256] = nc_f32_to_bf16_rn(v1 * inv * nc_bf16_to_f32(norm_w[tid + 256]));
    dst[tid + 512] = nc_f32_to_bf16_rn(v2 * inv * nc_bf16_to_f32(norm_w[tid + 512]));
}

// ============================================================================
// 11. Stage 4A: INT8 Per-Token 64K DSA KV Cache + GPU Radix Top-2048 Indexer +
//     16-Head-Fused Sparse MQA Prefill (`384 MiB` total KV at `64K`, 0 host sync!)
// ============================================================================

__device__ __forceinline__ float nc_warp_max(float v) {
    return leansonic::common::warp_max(v);
}

__device__ __forceinline__ uint32_t nc_float_to_sortable_u32(float f) {
    return leansonic::common::float_to_sortable_u32_raw(f);
}

// Store K[256], V[256], and LayerNorm'd idx_k[128] into per-token symmetric INT8 caches
// (`652 B/tok/layer` -> `384 MiB` at `64K` across 9 DSA layers). Grid: `B`, Block: `256`.
extern "C" __global__ void nc_dsa_kv_and_idx_k_store_batch_int8(
    const float* __restrict__ qkv_raw,    // [B, 4608] F32
    const float* __restrict__ idx_k_raw,  // [B, 128] F32
    const uint16_t* __restrict__ kn_w,    // [128] BF16
    const uint16_t* __restrict__ kn_b,    // [128] BF16
    int8_t* __restrict__ k_cache_i8,      // [max_ctx, 256] I8
    float* __restrict__ k_scale,          // [max_ctx] F32
    int8_t* __restrict__ v_cache_i8,      // [max_ctx, 256] I8
    float* __restrict__ v_scale,          // [max_ctx] F32
    int8_t* __restrict__ idx_k_i8,        // [max_ctx, 128] I8
    float* __restrict__ idx_k_scale,      // [max_ctx] F32
    const int* __restrict__ d_pos,        // nullable; device pos0
    int pos0,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int pos = ((d_pos != nullptr) ? d_pos[0] : pos0) + b;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qkv = qkv_raw + static_cast<size_t>(b) * 4608;
    const float* ikr = idx_k_raw + static_cast<size_t>(b) * 128;

    const float kv = qkv[4096 + tid];
    const float vv = qkv[4096 + 256 + tid];
    float kmax = nc_warp_max(fabsf(kv));
    float vmax = nc_warp_max(fabsf(vv));

    __shared__ float s_km[8], s_vm[8], s_sum[4], s_sq[4], s_im[4];
    if (lane == 0) {
        s_km[warp] = kmax;
        s_vm[warp] = vmax;
    }
    float ikv = (tid < 128) ? ikr[tid] : 0.0f;
    if (tid < 128) {
        float wsum = nc_warp_sum(ikv);
        if (lane == 0) s_sum[warp] = wsum;
    }
    __syncthreads();

    float tk = (lane < 8) ? s_km[lane] : 0.0f;
    float tv = (lane < 8) ? s_vm[lane] : 0.0f;
    tk = nc_warp_max(tk);
    tv = nc_warp_max(tv);
    const float k_sc = (tk > 0.0f) ? (tk * (1.0f / 127.0f)) : 1.0f;
    const float v_sc = (tv > 0.0f) ? (tv * (1.0f / 127.0f)) : 1.0f;
    const float k_inv = (tk > 0.0f) ? (127.0f / tk) : 0.0f;
    const float v_inv = (tv > 0.0f) ? (127.0f / tv) : 0.0f;

    int ki = __float2int_rn(kv * k_inv);
    int vi = __float2int_rn(vv * v_inv);
    ki = max(-127, min(127, ki));
    vi = max(-127, min(127, vi));
    k_cache_i8[static_cast<size_t>(pos) * 256 + tid] = static_cast<int8_t>(ki);
    v_cache_i8[static_cast<size_t>(pos) * 256 + tid] = static_cast<int8_t>(vi);
    if (tid == 0) {
        k_scale[pos] = k_sc;
        v_scale[pos] = v_sc;
    }

    float diff = 0.0f;
    if (tid < 128) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        diff = ikv - mean;
        float wsq = nc_warp_sum(diff * diff);
        if (lane == 0) s_sq[warp] = wsq;
    }
    __syncthreads();
    float ik_norm = 0.0f;
    if (tid < 128) {
        const float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float inv = rsqrtf(var + 1.0e-6f);
        ik_norm = diff * inv * nc_bf16_to_f32(kn_w[tid]) + nc_bf16_to_f32(kn_b[tid]);
        float im = nc_warp_max(fabsf(ik_norm));
        if (lane == 0) s_im[warp] = im;
    }
    __syncthreads();
    if (tid < 128) {
        const float ti = fmaxf(fmaxf(s_im[0], s_im[1]), fmaxf(s_im[2], s_im[3]));
        const float i_sc = (ti > 0.0f) ? (ti * (1.0f / 127.0f)) : 1.0f;
        const float i_inv = (ti > 0.0f) ? (127.0f / ti) : 0.0f;
        int ii = __float2int_rn(ik_norm * i_inv);
        ii = max(-127, min(127, ii));
        idx_k_i8[static_cast<size_t>(pos) * 128 + tid] = static_cast<int8_t>(ii);
        if (tid == 0) idx_k_scale[pos] = i_sc;
    }
}

// Batched LayerNorm BF16 [B, 3072] -> BF16 [B, 3072] (`grid = B`, `block = 256`).
extern "C" __global__ void nc_layernorm_3072_batch(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ b_bf16,
    uint16_t* __restrict__ out_bf16,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* src = x_bf16 + static_cast<size_t>(b) * 3072;
    uint16_t* dst = out_bf16 + static_cast<size_t>(b) * 3072;

    float vals[12];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float v = nc_bf16_to_f32(src[i * 256 + tid]);
        vals[i] = v;
        sum += v;
    }
    sum = nc_warp_sum(sum);
    // Issue #1482 (TensorFold#11778 self-audit): separate sm_sum / sm_sq banks eliminate
    // cross-warp WAR data races with 0 extra __syncthreads() and 0-ULP identical arithmetic.
    __shared__ float sm_sum[8];
    __shared__ float sm_sq[8];
    if (lane == 0) sm_sum[warp] = sum;
    __syncthreads();
    float tot = (lane < 8) ? sm_sum[lane] : 0.0f;
    const float mean = nc_warp_sum(tot) * (1.0f / 3072.0f);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float d = vals[i] - mean;
        vals[i] = d;
        sq = fmaf(d, d, sq);
    }
    sq = nc_warp_sum(sq);
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();
    float tot_sq = (lane < 8) ? sm_sq[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot_sq) * (1.0f / 3072.0f) + eps);

    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = i * 256 + tid;
        dst[idx] = nc_f32_to_bf16_rn(vals[i] * inv * nc_bf16_to_f32(w_bf16[idx]) + nc_bf16_to_f32(b_bf16[idx]));
    }
}

// Batched Lightning Indexer Pass 1 (Tensor Core `mma.m16n8k16`!):
// Groups `4` queries x `4` heads = `16` rows per CTA against `256` INT8 keys (`8` tiles of `BK=32`),
// computing `scores[b, t]` AND 2048-bin sortable-float histogram `hist[b, 0..2047]` (`10x+` faster!).
// Grid: `(ceil(max_seq / 256), ceil(B / 4))`, Block: `128` (`4` warps).
extern "C" __global__ void nc_dsa_indexer_scores_hist_batch_int8(
    const float* __restrict__ q_idx,       // [B, 4, 128] F32
    const float* __restrict__ w_idx,       // [B, 4] F32
    const int8_t* __restrict__ idx_k_i8,   // [max_ctx, 128] I8
    const float* __restrict__ idx_k_scale, // [max_ctx] F32
    float* __restrict__ scores,            // [B, score_stride] F32
    uint32_t* __restrict__ hist,           // [B, 2048] U32 (zeroed before launch)
    int pos0,
    int B,
    int score_stride
) {
    const int b0 = blockIdx.y * 4;
    if (b0 >= B) return;
    const int live_b = min(4, B - b0);
    const int max_seq_cta = pos0 + b0 + live_b;
    const int t_cta_base = blockIdx.x * 256;
    if (t_cta_base >= max_seq_cta) return;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t_lane = lane & 3; // 0..3

    // Load 4 queries x 4 heads x 128 dims -> FP16 [16][136] (4,352 B SMEM, padded +8 for 0 bank conflict)
    __shared__ uint16_t s_q[16][136];
    __shared__ uint16_t s_k[32][136]; // 8,704 B SMEM
    __shared__ float s_w[4][4];
    __shared__ float s_ksc[32];
    __shared__ float s_dots[16][32];  // 2,048 B SMEM

    for (int idx = tid; idx < 16 * 128; idx += 128) {
        const int row = idx >> 7; // 0..15 (qb * 4 + h)
        const int d = idx & 127;
        const int qb = row >> 2;
        const float v = (qb < live_b)
            ? q_idx[(static_cast<size_t>(b0 + qb) * 4 + (row & 3)) * 128 + d]
            : 0.0f;
        s_q[row][d] = nc_f32_to_f16_rn(v);
    }
    if (tid < 16) {
        const int qb = tid >> 2;
        const int h = tid & 3;
        s_w[qb][h] = (qb < live_b) ? (w_idx[static_cast<size_t>(b0 + qb) * 4 + h] * kNcIdxWScale) : 0.0f;
    }
    __syncthreads();

    for (int sub = 0; sub < 8; ++sub) {
        const int t_base = t_cta_base + sub * 32;
        if (t_base >= max_seq_cta) break;
        const int live_k = min(32, max_seq_cta - t_base);

        // Cooperatively load & fast bit-convert 32 INT8 keys -> FP16 s_k[32][136] (factor k_scale out!)
        if (tid < 32) {
            s_ksc[tid] = (tid < live_k) ? idx_k_scale[t_base + tid] : 0.0f;
        }
        for (int row = warp; row < 32; row += 4) {
            uint2* dst = reinterpret_cast<uint2*>(&s_k[row][lane * 4]);
            if (row < live_k) {
                const int pos = t_base + row;
                const uint32_t k4 = reinterpret_cast<const uint32_t*>(idx_k_i8 + static_cast<size_t>(pos) * 128)[lane];
                uint32_t h01, h23;
                nc_i8x4_to_f16x4(k4, h01, h23);
                *dst = make_uint2(h01, h23);
            } else {
                *dst = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Warp `warp` (0..3) computes `[16 x 8]` tile for keys `[warp*8 .. warp*8+7]` via 8 `mma.m16n8k16`!
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        const int k_row_base = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            const void* pa = &s_q[lane & 15][ks + ((lane >> 4) * 8)];
            const void* pb = &s_k[k_row_base + (lane & 7)][ks + (((lane >> 3) & 1) * 8)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pa))) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pb))) : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        s_dots[g][k_row_base + 2 * t_lane]         = c0;
        s_dots[g][k_row_base + 2 * t_lane + 1]     = c1;
        s_dots[g + 8][k_row_base + 2 * t_lane]     = c2;
        s_dots[g + 8][k_row_base + 2 * t_lane + 1] = c3;
        __syncthreads();

        // 128 threads = 4 queries (`warp = 0..3`) x 32 keys (`lane = 0..31`) reduce over 4 heads!
        // Since `s_ksc[lane] >= 0`, `relu(ks * dot) == ks * relu(dot)` exact!
        if (warp < live_b) {
            const int b = b0 + warp;
            const int t = t_base + lane;
            const int seq_len = pos0 + b + 1;
            if (t < seq_len) {
                const int r0 = warp * 4;
                float tot = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float d = s_dots[r0 + h][lane];
                    if (d > 0.0f) tot = fmaf(s_w[warp][h], d, tot);
                }
                tot *= s_ksc[lane];
                scores[static_cast<size_t>(b) * score_stride + t] = tot;
                const uint32_t bin = nc_float_to_sortable_u32(tot) >> 21;
                atomicAdd(&hist[static_cast<size_t>(b) * 2048 + bin], 1u);
            }
        }
        __syncthreads();
    }
}

// Issue #1416: Single-Row (`B=1`) Long-Context INT8 DSA Pass 1 Transposed 16-Key x 4-Head MMA!
// Assigns 16 INT8 keys to A (`[16 x 16]`) and 4 Q heads + 4 zeros to B (`[16 x 8]`), halving
// `mma.sync.m16n8k16` count (`256 -> 128` per 256 keys), eliminating BOTH `s_dots` AND `s_k` SMEM
// (`2,192 B` total SMEM -> 100% occupancy!) via 128-bit coalesced `LDG.E.128` direct-to-register
// unpack + `__shfl_sync`, and warp-aggregating histogram atomics via `__match_any_sync` (`+0 B` VRAM).
// Grid: `(ceil(seq_len / 256), 1, 1)`, Block: `128` (`4` warps, `4` iters x `16` keys/warp = `256` keys/CTA).
extern "C" __global__ void nc_dsa_indexer_scores_hist_single_16x4_int8(
    const float* __restrict__ q_idx,       // [4, 128] F32
    const float* __restrict__ w_idx,       // [4] F32
    const int8_t* __restrict__ idx_k_i8,   // [max_ctx, 128] I8
    const float* __restrict__ idx_k_scale, // [max_ctx] F32
    float* __restrict__ scores,            // [score_stride] F32
    uint32_t* __restrict__ hist,           // [2048] U32 (zeroed before launch)
    int seq_len
) {
    const int t_cta_base = blockIdx.x * 256;
    if (t_cta_base >= seq_len) return;

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int u = lane & 3;      // 0..3

    // ONLY 2,176 B + 16 B = 2,192 B SMEM (ZERO s_k, ZERO s_dots, 100% SM occupancy!)
    __shared__ uint16_t s_q[8][136];
    __shared__ float s_w[4];

    for (int idx = tid; idx < 8 * 128; idx += 128) {
        const int row = idx >> 7; // 0..7
        const int d = idx & 127;
        s_q[row][d] = (row < 4) ? nc_f32_to_f16_rn(q_idx[row * 128 + d]) : 0u;
    }
    if (tid < 4) {
        s_w[tid] = w_idx[tid] * kNcIdxWScale;
    }
    __syncthreads();

    // Preload all 8 K-slices of Q (`B` operand) once per CTA into registers.
    unsigned qb0[8], qb1[8];
    #pragma unroll
    for (int k_step = 0; k_step < 8; ++k_step) {
        const int ks = k_step * 16;
        const void* pb = &s_q[lane & 7][ks + (((lane >> 3) & 1) * 8)];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
            : "=r"(qb0[k_step]), "=r"(qb1[k_step])
            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pb))) : "memory");
    }
    const float w0 = s_w[0];
    const float w1 = s_w[1];
    const float w2 = s_w[2];
    const float w3 = s_w[3];

    const uint32_t perm_sel = (u & 1) ? 0x7632u : 0x5410u;

    for (int r = 0; r < 4; ++r) {
        const int t_warp = t_cta_base + r * 64 + warp * 16;
        if (t_warp >= seq_len) break; // warp-uniform early exit!
        const int live_k = min(16, seq_len - t_warp);

        // 4 coalesced 128-bit (`uint4`) global loads per lane = ALL 16 keys x 128 B at 100% L2 sector efficiency!
        const bool v0 = (g < live_k);
        const bool v8 = (g + 8 < live_k);
        const uint4* p0 = reinterpret_cast<const uint4*>(
            idx_k_i8 + static_cast<size_t>(t_warp + g) * 128);
        const uint4* p8 = reinterpret_cast<const uint4*>(
            idx_k_i8 + static_cast<size_t>(t_warp + g + 8) * 128);
        const uint4 k0_lo = v0 ? p0[u]     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k0_hi = v0 ? p0[4 + u] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k8_lo = v8 ? p8[u]     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k8_hi = v8 ? p8[4 + u] : make_uint4(0u, 0u, 0u, 0u);

        // 8 `mma.m16n8k16` across K = 0, 16, ..., 112 directly from registers (ZERO s_k SMEM, ZERO sync!)
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src = (g << 2) | s;
            const uint32_t x0 = __shfl_sync(0xffffffffu, k0_lo.x, src);
            const uint32_t y0 = __shfl_sync(0xffffffffu, k0_lo.y, src);
            const uint32_t z0 = __shfl_sync(0xffffffffu, k0_lo.z, src);
            const uint32_t w0_k = __shfl_sync(0xffffffffu, k0_lo.w, src);
            const uint32_t pk0 = __byte_perm((u < 2) ? x0 : y0, (u < 2) ? z0 : w0_k, perm_sel);
            unsigned a0, a1, a2, a3;
            nc_i8x4_to_f16x4(pk0, a0, a2);

            const uint32_t x8 = __shfl_sync(0xffffffffu, k8_lo.x, src);
            const uint32_t y8 = __shfl_sync(0xffffffffu, k8_lo.y, src);
            const uint32_t z8 = __shfl_sync(0xffffffffu, k8_lo.z, src);
            const uint32_t w8_k = __shfl_sync(0xffffffffu, k8_lo.w, src);
            const uint32_t pk8 = __byte_perm((u < 2) ? x8 : y8, (u < 2) ? z8 : w8_k, perm_sel);
            nc_i8x4_to_f16x4(pk8, a1, a3);

            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0[s]), "r"(qb1[s]));
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int src = (g << 2) | s;
            const uint32_t x0 = __shfl_sync(0xffffffffu, k0_hi.x, src);
            const uint32_t y0 = __shfl_sync(0xffffffffu, k0_hi.y, src);
            const uint32_t z0 = __shfl_sync(0xffffffffu, k0_hi.z, src);
            const uint32_t w0_k = __shfl_sync(0xffffffffu, k0_hi.w, src);
            const uint32_t pk0 = __byte_perm((u < 2) ? x0 : y0, (u < 2) ? z0 : w0_k, perm_sel);
            unsigned a0, a1, a2, a3;
            nc_i8x4_to_f16x4(pk0, a0, a2);

            const uint32_t x8 = __shfl_sync(0xffffffffu, k8_hi.x, src);
            const uint32_t y8 = __shfl_sync(0xffffffffu, k8_hi.y, src);
            const uint32_t z8 = __shfl_sync(0xffffffffu, k8_hi.z, src);
            const uint32_t w8_k = __shfl_sync(0xffffffffu, k8_hi.w, src);
            const uint32_t pk8 = __byte_perm((u < 2) ? x8 : y8, (u < 2) ? z8 : w8_k, perm_sel);
            nc_i8x4_to_f16x4(pk8, a1, a3);

            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(qb0[4 + s]), "r"(qb1[4 + s]));
        }

        // Uniform warp shuffle exchanging heads {0,1} <-> {2,3} between u=0 and u=1
        const float d0_h2 = __shfl_xor_sync(0xffffffffu, c0, 1);
        const float d0_h3 = __shfl_xor_sync(0xffffffffu, c1, 1);
        const float d8_h0 = __shfl_xor_sync(0xffffffffu, c2, 1);
        const float d8_h1 = __shfl_xor_sync(0xffffffffu, c3, 1);

        const int key_off = g + (u << 3);
        const bool active_key = (u < 2) && (key_off < live_k);
        uint32_t bin = 0u;
        if (active_key) {
            const int t = t_warp + key_off;
            const float h0 = (u == 0) ? c0 : d8_h0;
            const float h1 = (u == 0) ? c1 : d8_h1;
            const float h2 = (u == 0) ? d0_h2 : c2;
            const float h3 = (u == 0) ? d0_h3 : c3;
            float tot = 0.0f;
            if (h0 > 0.0f) tot = fmaf(w0, h0, tot);
            if (h1 > 0.0f) tot = fmaf(w1, h1, tot);
            if (h2 > 0.0f) tot = fmaf(w2, h2, tot);
            if (h3 > 0.0f) tot = fmaf(w3, h3, tot);
            tot *= idx_k_scale[t];
            scores[t] = tot;
            bin = nc_float_to_sortable_u32(tot) >> 21;
        }
        // Warp-aggregated exact histogram update (eliminates intra-warp L2 atomic contention!)
        const uint32_t active_mask = __ballot_sync(0xffffffffu, active_key);
        if (active_key) {
            const uint32_t peer_mask = __match_any_sync(active_mask, bin);
            const int leader = __ffs(peer_mask) - 1;
            if (lane == leader) {
                atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peer_mask)));
            }
        }
    }
}

// Batched Lightning Indexer Pass 2: selects top-2048 indices per query `b` using 2048-bin histogram
// on GPU (`grid = B`, `block = 256`, `float4` vectorized scan + warp-parallel prefix, ZERO host sync!).
extern "C" __global__ void nc_dsa_topk2048_select_batch(
    const float* __restrict__ scores,    // [B, score_stride] F32
    const uint32_t* __restrict__ hist,   // [B, 2048] U32
    int* __restrict__ topk_idx,          // [B, 2048] I32
    int pos0,
    int B,
    int score_stride
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int seq_len = pos0 + b + 1;
    const int tid = threadIdx.x;
    int* out_row = topk_idx + static_cast<size_t>(b) * kNcDsaTopK;

    if (seq_len <= kNcDsaTopK) {
        for (int t = tid; t < seq_len; t += 256) out_row[t] = t;
        return;
    }

    const uint32_t* hist_row = hist + static_cast<size_t>(b) * 2048;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_blk_sum[256];
    uint32_t local_sum = 0u;
    // Thread `tid` owns 8 contiguous bins in reverse order: `bin = 2047 - tid*8 .. 2040 - tid*8`
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bin = 2047 - (tid * 8 + i);
        const uint32_t c = hist_row[bin];
        s_hist[bin] = c;
        local_sum += c;
    }
    s_blk_sum[tid] = local_sum;
    __syncthreads();

    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_tie_budget;
    if (tid == 0) {
        uint32_t cum = 0u;
        int tb = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_blk_sum[g];
            if (cum + gs >= static_cast<uint32_t>(kNcDsaTopK)) {
                for (int i = 0; i < 8; ++i) {
                    const int bin = 2047 - (g * 8 + i);
                    const uint32_t c = s_hist[bin];
                    if (cum + c >= static_cast<uint32_t>(kNcDsaTopK)) {
                        tb = bin;
                        break;
                    }
                    cum += c;
                }
                break;
            }
            cum += gs;
        }
        s_thresh_bin = static_cast<uint32_t>(tb);
        s_tie_budget = static_cast<uint32_t>(kNcDsaTopK) - cum;
    }
    __syncthreads();

    const uint32_t tb = s_thresh_bin;
    const float* score_row = scores + static_cast<size_t>(b) * score_stride;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool aligned16 = (reinterpret_cast<unsigned long long>(score_row) & 15ULL) == 0ULL;
    const float4* s4 = reinterpret_cast<const float4*>(score_row);
    // Issue #1346: Deterministic 1024-key tiled warp/block prefix-sum compaction (zero atomicAdd,
    // 0 B extra SMEM via double-buffered slots in dead `s_blk_sum[0..31]`, strictly ascending `t`!).
    uint32_t base_strict = 0u;
    uint32_t base_tie = static_cast<uint32_t>(kNcDsaTopK) - s_tie_budget;
    const int n_tiles = (seq_len + 1023) >> 10;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = (tile << 10) + (tid << 2);
        uint32_t smask = 0u;
        uint32_t tmask = 0u;
        if (aligned16 && t0 + 4 <= seq_len) {
            const float4 v = s4[t0 >> 2];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bin = nc_float_to_sortable_u32(vals[j]) >> 21;
                if (bin > tb) {
                    smask |= (1u << j);
                } else if (bin == tb) {
                    tmask |= (1u << j);
                }
            }
        } else if (t0 < seq_len) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t0 + j < seq_len) {
                    const uint32_t bin = nc_float_to_sortable_u32(score_row[t0 + j]) >> 21;
                    if (bin > tb) {
                        smask |= (1u << j);
                    } else if (bin == tb) {
                        tmask |= (1u << j);
                    }
                }
            }
        }
        const uint32_t sc = static_cast<uint32_t>(__popc(smask));
        const uint32_t tc = static_cast<uint32_t>(__popc(tmask));
        uint32_t sw = sc;
        uint32_t tw = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t us = __shfl_up_sync(0xFFFFFFFFu, sw, off);
            const uint32_t ut = __shfl_up_sync(0xFFFFFFFFu, tw, off);
            if (lane >= off) {
                sw += us;
                tw += ut;
            }
        }
        const uint32_t s_excl_warp = sw - sc;
        const uint32_t t_excl_warp = tw - tc;
        const int db_off = (tile & 1) << 4;
        if (lane == 31) {
            s_blk_sum[db_off + warp] = sw;
            s_blk_sum[db_off + 8 + warp] = tw;
        }
        __syncthreads();

        uint32_t s_warp_base = base_strict;
        uint32_t t_warp_base = base_tie;
        uint32_t s_tile_tot = 0u;
        uint32_t t_tile_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t ws = s_blk_sum[db_off + w];
            const uint32_t wt = s_blk_sum[db_off + 8 + w];
            if (w < warp) {
                s_warp_base += ws;
                t_warp_base += wt;
            }
            s_tile_tot += ws;
            t_tile_tot += wt;
        }
        if ((smask | tmask) != 0u) {
            uint32_t sp = s_warp_base + s_excl_warp;
            uint32_t tp = t_warp_base + t_excl_warp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (smask & (1u << j)) {
                    if (sp < static_cast<uint32_t>(kNcDsaTopK)) out_row[sp] = t0 + j;
                    ++sp;
                } else if (tmask & (1u << j)) {
                    if (tp < static_cast<uint32_t>(kNcDsaTopK)) out_row[tp] = t0 + j;
                    ++tp;
                }
            }
        }
        base_strict += s_tile_tot;
        base_tie += t_tile_tot;
    }
}

// ============================================================================
// Issue #1404 (Strata#11136 clean-room): Chunk-Parallel 0-ULP Exact Top-2048
// DSMEM-free, CUDA-Graph-safe, < 16 KiB pre-allocated scratch (`8,256 B` for
// `B <= 8`, `seq_len <= 1,048,576`, `chunk = 4096`), 100% bit-identical index
// order & tie-breaking vs single-CTA `nc_dsa_topk2048_select_batch`.
// ============================================================================

// Stage 0: Find exact threshold bin & tie budget per query row (`grid=(B,1,1)`, `block=256`).
extern "C" __global__ void __launch_bounds__(256, 2) nc_dsa_topk2048_find_thresh_batch(
    const uint32_t* __restrict__ hist,   // [B, 2048] U32
    uint2* __restrict__ thresh_out,      // [B] (thresh_bin, tie_budget)
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const uint32_t* hist_row = hist + static_cast<size_t>(b) * 2048;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_blk_sum[256];
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bin = 2047 - (tid * 8 + i);
        const uint32_t c = hist_row[bin];
        s_hist[bin] = c;
        local_sum += c;
    }
    s_blk_sum[tid] = local_sum;
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        int tb = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_blk_sum[g];
            if (cum + gs >= static_cast<uint32_t>(kNcDsaTopK)) {
                for (int i = 0; i < 8; ++i) {
                    const int bin = 2047 - (g * 8 + i);
                    const uint32_t c = s_hist[bin];
                    if (cum + c >= static_cast<uint32_t>(kNcDsaTopK)) {
                        tb = bin;
                        break;
                    }
                    cum += c;
                }
                break;
            }
            cum += gs;
        }
        thresh_out[b] = make_uint2(static_cast<uint32_t>(tb), static_cast<uint32_t>(kNcDsaTopK) - cum);
    }
}

// Stage 1: Chunk-parallel exact (strict_cnt, tie_cnt) count (`grid=(n_chunks, B, 1)`, `block=256`).
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_topk2048_par_count_batch(
    const float* __restrict__ scores,    // [B, score_stride] F32
    const uint2* __restrict__ thresh_in, // [B] (thresh_bin, tie_budget)
    uint32_t* __restrict__ chunk_counts, // [B, 256] packed u16 (strict | (tie << 16))
    int pos0,
    int B,
    int score_stride
) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= 256) return;
    const int tid = threadIdx.x;
    const int seq_len = pos0 + b + 1;
    const int chunk_base = c << 12; // c * 4096
    if (chunk_base >= seq_len) {
        if (tid == 0) chunk_counts[b * 256 + c] = 0u;
        return;
    }

    const uint32_t tb = thresh_in[b].x;
    const float* score_row = scores + static_cast<size_t>(b) * score_stride;
    const bool aligned16 = (reinterpret_cast<unsigned long long>(score_row) & 15ULL) == 0ULL;
    const float4* s4 = reinterpret_cast<const float4*>(score_row);
    uint32_t sc = 0u;
    uint32_t tc = 0u;

    #pragma unroll
    for (int local_tile = 0; local_tile < 4; ++local_tile) {
        const int t0 = chunk_base + (local_tile << 10) + (tid << 2);
        if (aligned16 && t0 + 4 <= seq_len) {
            const float4 v = s4[t0 >> 2];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bin = nc_float_to_sortable_u32(vals[j]) >> 21;
                if (bin > tb) ++sc;
                else if (bin == tb) ++tc;
            }
        } else if (t0 < seq_len) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t0 + j < seq_len) {
                    const uint32_t bin = nc_float_to_sortable_u32(score_row[t0 + j]) >> 21;
                    if (bin > tb) ++sc;
                    else if (bin == tb) ++tc;
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sc += __shfl_down_sync(0xFFFFFFFFu, sc, off);
        tc += __shfl_down_sync(0xFFFFFFFFu, tc, off);
    }
    __shared__ uint32_t s_sum[16];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_sum[warp] = sc;
        s_sum[8 + warp] = tc;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t s_tot = 0u;
        uint32_t t_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_tot += s_sum[w];
            t_tot += s_sum[8 + w];
        }
        chunk_counts[b * 256 + c] = (s_tot & 0xFFFFu) | ((t_tot & 0xFFFFu) << 16);
    }
}

// Stage 2: Chunk-parallel deterministic prefix-sum scatter (`grid=(n_chunks, B, 1)`, `block=256`).
// Empty or tie-saturated chunks exit in O(1) without touching global `scores`.
extern "C" __global__ void __launch_bounds__(256, 4) nc_dsa_topk2048_par_scatter_batch(
    const float* __restrict__ scores,      // [B, score_stride] F32
    const uint2* __restrict__ thresh_in,   // [B] (thresh_bin, tie_budget)
    const uint32_t* __restrict__ chunk_counts, // [B, 256] packed u16
    int* __restrict__ topk_idx,            // [B, 2048] I32
    int pos0,
    int B,
    int score_stride
) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B || c >= 256) return;
    const int tid = threadIdx.x;
    const int seq_len = pos0 + b + 1;
    if (seq_len <= kNcDsaTopK) {
        if (c == 0) {
            int* out_row = topk_idx + static_cast<size_t>(b) * kNcDsaTopK;
            for (int t = tid; t < seq_len; t += 256) out_row[t] = t;
        }
        return;
    }
    const uint32_t my_packed = chunk_counts[b * 256 + c];
    if (my_packed == 0u) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk_base = c << 12;
    const uint2 th = thresh_in[b];
    const uint32_t tb = th.x;
    const uint32_t tie_budget = th.y;

    // Exact exclusive chunk prefix sum over `0..c-1` (`c < 256 = blockDim.x`, L2-hot).
    const uint32_t pk = (tid < c) ? chunk_counts[b * 256 + tid] : 0u;
    uint32_t ps = pk & 0xFFFFu;
    uint32_t pt = pk >> 16;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ps += __shfl_down_sync(0xFFFFFFFFu, ps, off);
        pt += __shfl_down_sync(0xFFFFFFFFu, pt, off);
    }
    __shared__ uint32_t s_blk_sum[32];
    if (lane == 0) {
        s_blk_sum[warp] = ps;
        s_blk_sum[8 + warp] = pt;
    }
    __syncthreads();

    uint32_t prev_strict = 0u;
    uint32_t prev_tie = 0u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        prev_strict += s_blk_sum[w];
        prev_tie += s_blk_sum[8 + w];
    }
    uint32_t base_strict = prev_strict;
    uint32_t base_tie = (static_cast<uint32_t>(kNcDsaTopK) - tie_budget) + prev_tie;
    if ((my_packed & 0xFFFFu) == 0u && base_tie >= static_cast<uint32_t>(kNcDsaTopK)) {
        return;
    }
    __syncthreads();

    const float* score_row = scores + static_cast<size_t>(b) * score_stride;
    int* out_row = topk_idx + static_cast<size_t>(b) * kNcDsaTopK;
    const bool aligned16 = (reinterpret_cast<unsigned long long>(score_row) & 15ULL) == 0ULL;
    const float4* s4 = reinterpret_cast<const float4*>(score_row);

    #pragma unroll
    for (int local_tile = 0; local_tile < 4; ++local_tile) {
        const int t0 = chunk_base + (local_tile << 10) + (tid << 2);
        uint32_t smask = 0u;
        uint32_t tmask = 0u;
        if (aligned16 && t0 + 4 <= seq_len) {
            const float4 v = s4[t0 >> 2];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bin = nc_float_to_sortable_u32(vals[j]) >> 21;
                if (bin > tb) {
                    smask |= (1u << j);
                } else if (bin == tb) {
                    tmask |= (1u << j);
                }
            }
        } else if (t0 < seq_len) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t0 + j < seq_len) {
                    const uint32_t bin = nc_float_to_sortable_u32(score_row[t0 + j]) >> 21;
                    if (bin > tb) {
                        smask |= (1u << j);
                    } else if (bin == tb) {
                        tmask |= (1u << j);
                    }
                }
            }
        }
        const uint32_t sc = static_cast<uint32_t>(__popc(smask));
        const uint32_t tc = static_cast<uint32_t>(__popc(tmask));
        uint32_t sw = sc;
        uint32_t tw = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t us = __shfl_up_sync(0xFFFFFFFFu, sw, off);
            const uint32_t ut = __shfl_up_sync(0xFFFFFFFFu, tw, off);
            if (lane >= off) {
                sw += us;
                tw += ut;
            }
        }
        const uint32_t s_excl_warp = sw - sc;
        const uint32_t t_excl_warp = tw - tc;
        const int db_off = (local_tile & 1) << 4;
        if (lane == 31) {
            s_blk_sum[db_off + warp] = sw;
            s_blk_sum[db_off + 8 + warp] = tw;
        }
        __syncthreads();

        uint32_t s_warp_base = base_strict;
        uint32_t t_warp_base = base_tie;
        uint32_t s_tile_tot = 0u;
        uint32_t t_tile_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t ws = s_blk_sum[db_off + w];
            const uint32_t wt = s_blk_sum[db_off + 8 + w];
            if (w < warp) {
                s_warp_base += ws;
                t_warp_base += wt;
            }
            s_tile_tot += ws;
            t_tile_tot += wt;
        }
        if ((smask | tmask) != 0u) {
            uint32_t sp = s_warp_base + s_excl_warp;
            uint32_t tp = t_warp_base + t_excl_warp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (smask & (1u << j)) {
                    if (sp < static_cast<uint32_t>(kNcDsaTopK)) out_row[sp] = t0 + j;
                    ++sp;
                } else if (tmask & (1u << j)) {
                    if (tp < static_cast<uint32_t>(kNcDsaTopK)) out_row[tp] = t0 + j;
                    ++tp;
                }
            }
        }
        base_strict += s_tile_tot;
        base_tie += t_tile_tot;
    }
}

// Split-KV INT8 MQA Decode (`grid = (16, n_splits)`, `block = 256`, `2x` less KV bandwidth!).
extern "C" __global__ void nc_dsa_mqa_decode_split_int8(
    const float* __restrict__ q_raw,      // [16, 256] F32
    const int8_t* __restrict__ k_cache,   // [max_ctx, 256] I8
    const float* __restrict__ k_scale,    // [max_ctx] F32
    const int8_t* __restrict__ v_cache,   // [max_ctx, 256] I8
    const float* __restrict__ v_scale,    // [max_ctx] F32
    const int* __restrict__ topk_idx,     // nullable
    uint16_t* __restrict__ out_bf16,      // [16, 256] BF16
    float* __restrict__ split_o,          // [n_splits, 16, 256] F32
    float* __restrict__ split_ml,         // [n_splits, 16, 2] F32
    const int* __restrict__ d_pos,        // nullable
    int n_attend_imm,
    int n_splits
) {
    const int n_attend = (topk_idx == nullptr && d_pos != nullptr) ? (d_pos[0] + 1 + n_attend_imm) : n_attend_imm;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    if (h >= kNcDsaHeads || sp >= n_splits) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qh = q_raw + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int idx = t_start + warp; idx < t_end; idx += 8) {
        const int pos = (topk_idx != nullptr) ? topk_idx[idx] : idx;
        const uint2 kv = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint2 vv = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];

        float dot = 0.0f;
        dot = fmaf(qv[0], static_cast<float>(static_cast<int8_t>(kv.x & 0xFFu)),         dot);
        dot = fmaf(qv[1], static_cast<float>(static_cast<int8_t>((kv.x >> 8) & 0xFFu)),  dot);
        dot = fmaf(qv[2], static_cast<float>(static_cast<int8_t>((kv.x >> 16) & 0xFFu)), dot);
        dot = fmaf(qv[3], static_cast<float>(static_cast<int8_t>((kv.x >> 24) & 0xFFu)), dot);
        dot = fmaf(qv[4], static_cast<float>(static_cast<int8_t>(kv.y & 0xFFu)),         dot);
        dot = fmaf(qv[5], static_cast<float>(static_cast<int8_t>((kv.y >> 8) & 0xFFu)),  dot);
        dot = fmaf(qv[6], static_cast<float>(static_cast<int8_t>((kv.y >> 16) & 0xFFu)), dot);
        dot = fmaf(qv[7], static_cast<float>(static_cast<int8_t>((kv.y >> 24) & 0xFFu)), dot);
        dot = nc_warp_sum(dot) * ks;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = nc_fast_exp(m_w - m_new);
        const float p = nc_fast_exp(dot - m_new);
        const float pv = p * vs;
        l_w = l_w * alpha + p;
        acc[0] = fmaf(pv, static_cast<float>(static_cast<int8_t>(vv.x & 0xFFu)),         acc[0] * alpha);
        acc[1] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 8) & 0xFFu)),  acc[1] * alpha);
        acc[2] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 16) & 0xFFu)), acc[2] * alpha);
        acc[3] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 24) & 0xFFu)), acc[3] * alpha);
        acc[4] = fmaf(pv, static_cast<float>(static_cast<int8_t>(vv.y & 0xFFu)),         acc[4] * alpha);
        acc[5] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 8) & 0xFFu)),  acc[5] * alpha);
        acc[6] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 16) & 0xFFu)), acc[6] * alpha);
        acc[7] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 24) & 0xFFu)), acc[7] * alpha);
        m_w = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    if (n_splits == 1) {
        out_bf16[h * 256 + d] = nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    } else {
        split_o[(sp * kNcDsaHeads + h) * 256 + d] = o_tot;
        if (d == 0) {
            split_ml[(sp * kNcDsaHeads + h) * 2 + 0] = m_tot;
            split_ml[(sp * kNcDsaHeads + h) * 2 + 1] = l_tot;
        }
    }
}

__device__ __forceinline__ void nc_dsa_mqa_int8_accum_step(
    const float qv[8],
    uint2 kv,
    uint2 vv,
    float ks,
    float vs,
    float& m_w,
    float& l_w,
    float acc[8]
) {
    float dot = 0.0f;
    dot = fmaf(qv[0], static_cast<float>(static_cast<int8_t>(kv.x & 0xFFu)),         dot);
    dot = fmaf(qv[1], static_cast<float>(static_cast<int8_t>((kv.x >> 8) & 0xFFu)),  dot);
    dot = fmaf(qv[2], static_cast<float>(static_cast<int8_t>((kv.x >> 16) & 0xFFu)), dot);
    dot = fmaf(qv[3], static_cast<float>(static_cast<int8_t>((kv.x >> 24) & 0xFFu)), dot);
    dot = fmaf(qv[4], static_cast<float>(static_cast<int8_t>(kv.y & 0xFFu)),         dot);
    dot = fmaf(qv[5], static_cast<float>(static_cast<int8_t>((kv.y >> 8) & 0xFFu)),  dot);
    dot = fmaf(qv[6], static_cast<float>(static_cast<int8_t>((kv.y >> 16) & 0xFFu)), dot);
    dot = fmaf(qv[7], static_cast<float>(static_cast<int8_t>((kv.y >> 24) & 0xFFu)), dot);
    dot = nc_warp_sum(dot) * ks;

    const float m_new = fmaxf(m_w, dot);
    const float alpha = nc_fast_exp(m_w - m_new);
    const float p = nc_fast_exp(dot - m_new);
    const float pv = p * vs;
    l_w = l_w * alpha + p;
    acc[0] = fmaf(pv, static_cast<float>(static_cast<int8_t>(vv.x & 0xFFu)),         acc[0] * alpha);
    acc[1] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 8) & 0xFFu)),  acc[1] * alpha);
    acc[2] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 16) & 0xFFu)), acc[2] * alpha);
    acc[3] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.x >> 24) & 0xFFu)), acc[3] * alpha);
    acc[4] = fmaf(pv, static_cast<float>(static_cast<int8_t>(vv.y & 0xFFu)),         acc[4] * alpha);
    acc[5] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 8) & 0xFFu)),  acc[5] * alpha);
    acc[6] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 16) & 0xFFu)), acc[6] * alpha);
    acc[7] = fmaf(pv, static_cast<float>(static_cast<int8_t>((vv.y >> 24) & 0xFFu)), acc[7] * alpha);
    m_w = m_new;
}

// Issue #1331: 4-step KV-prefetch unrolled Split-KV INT8 MQA Decode (`0-ULP` bit-exact with 1-step!).
// Prefetches 4 independent topk_idx + INT8 K/V + scale streams into registers before executing
// sequential online-softmax accumulation -> hides 2-hop scattered 64K DRAM latency!
extern "C" __global__ void nc_dsa_mqa_decode_split_int8_u4(
    const float* __restrict__ q_raw,
    const int8_t* __restrict__ k_cache,
    const float* __restrict__ k_scale,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ v_scale,
    const int* __restrict__ topk_idx,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ split_o,
    float* __restrict__ split_ml,
    const int* __restrict__ d_pos,
    int n_attend_imm,
    int n_splits
) {
    const int n_attend = (topk_idx == nullptr && d_pos != nullptr) ? (d_pos[0] + 1 + n_attend_imm) : n_attend_imm;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    if (h >= kNcDsaHeads || sp >= n_splits) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qh = q_raw + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int idx = t_start + warp;
    for (; idx + 24 < t_end; idx += 32) {
        const int pos0 = (topk_idx != nullptr) ? topk_idx[idx]      : idx;
        const int pos1 = (topk_idx != nullptr) ? topk_idx[idx + 8]  : (idx + 8);
        const int pos2 = (topk_idx != nullptr) ? topk_idx[idx + 16] : (idx + 16);
        const int pos3 = (topk_idx != nullptr) ? topk_idx[idx + 24] : (idx + 24);

        const uint2 kv0 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint2 vv0 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos0) * 256)[lane];
        const float ks0 = k_scale[pos0];
        const float vs0 = v_scale[pos0];

        const uint2 kv1 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint2 vv1 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos1) * 256)[lane];
        const float ks1 = k_scale[pos1];
        const float vs1 = v_scale[pos1];

        const uint2 kv2 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint2 vv2 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos2) * 256)[lane];
        const float ks2 = k_scale[pos2];
        const float vs2 = v_scale[pos2];

        const uint2 kv3 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos3) * 256)[lane];
        const uint2 vv3 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos3) * 256)[lane];
        const float ks3 = k_scale[pos3];
        const float vs3 = v_scale[pos3];

        nc_dsa_mqa_int8_accum_step(qv, kv0, vv0, ks0, vs0, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv1, vv1, ks1, vs1, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv2, vv2, ks2, vs2, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv3, vv3, ks3, vs3, m_w, l_w, acc);
    }
    for (; idx < t_end; idx += 8) {
        const int pos = (topk_idx != nullptr) ? topk_idx[idx] : idx;
        const uint2 kv = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint2 vv = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];
        nc_dsa_mqa_int8_accum_step(qv, kv, vv, ks, vs, m_w, l_w, acc);
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    if (n_splits == 1) {
        out_bf16[h * 256 + d] = nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
    } else {
        split_o[(sp * kNcDsaHeads + h) * 256 + d] = o_tot;
        if (d == 0) {
            split_ml[(sp * kNcDsaHeads + h) * 2 + 0] = m_tot;
            split_ml[(sp * kNcDsaHeads + h) * 2 + 1] = l_tot;
        }
    }
}

// Issue #1346 / #1339: Batched B-row Split-KV INT8 MQA Decode (`u4` 4-step KV prefetch) for MTP verify.
// Grid: `(16, n_splits, B)`, Block: `256`. Preserves exact per-row `u4` reduction order (`0-ULP`
// bit-exact with single-row `nc_dsa_mqa_decode_split_int8_u4`) while cutting 8-layer split launches
// from `32 -> 8` at `B = 4` and reusing idle `wave_mid_bf16` + `idx_topk_sub` (`0 B` extra VRAM).
extern "C" __global__ void nc_dsa_mqa_decode_split_int8_u4_batch(
    const float* __restrict__ qkv_raw,    // [B, 4608] F32
    const int8_t* __restrict__ k_cache,   // [max_ctx, 256] I8
    const float* __restrict__ k_scale,    // [max_ctx] F32
    const int8_t* __restrict__ v_cache,   // [max_ctx, 256] I8
    const float* __restrict__ v_scale,    // [max_ctx] F32
    const int* __restrict__ topk_idx,     // [B, 2048] I32 (non-null)
    float* __restrict__ split_o,          // [B, n_splits, 16, 256] F32
    float* __restrict__ split_ml,         // [B, n_splits, 16, 2] F32
    int n_attend,
    int n_splits,
    int B
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= kNcDsaHeads || sp >= n_splits || t >= B) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float* qh = qkv_raw + static_cast<size_t>(t) * 4608 + h * 256 + lane * 8;
    const int* row_topk = topk_idx + static_cast<size_t>(t) * kNcDsaTopK;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int idx = t_start + warp;
    for (; idx + 24 < t_end; idx += 32) {
        const int pos0 = row_topk[idx];
        const int pos1 = row_topk[idx + 8];
        const int pos2 = row_topk[idx + 16];
        const int pos3 = row_topk[idx + 24];

        const uint2 kv0 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint2 vv0 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos0) * 256)[lane];
        const float ks0 = k_scale[pos0];
        const float vs0 = v_scale[pos0];

        const uint2 kv1 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint2 vv1 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos1) * 256)[lane];
        const float ks1 = k_scale[pos1];
        const float vs1 = v_scale[pos1];

        const uint2 kv2 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint2 vv2 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos2) * 256)[lane];
        const float ks2 = k_scale[pos2];
        const float vs2 = v_scale[pos2];

        const uint2 kv3 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos3) * 256)[lane];
        const uint2 vv3 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos3) * 256)[lane];
        const float ks3 = k_scale[pos3];
        const float vs3 = v_scale[pos3];

        nc_dsa_mqa_int8_accum_step(qv, kv0, vv0, ks0, vs0, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv1, vv1, ks1, vs1, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv2, vv2, ks2, vs2, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv3, vv3, ks3, vs3, m_w, l_w, acc);
    }
    for (; idx < t_end; idx += 8) {
        const int pos = row_topk[idx];
        const uint2 kv = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint2 vv = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];
        nc_dsa_mqa_int8_accum_step(qv, kv, vv, ks, vs, m_w, l_w, acc);
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    const size_t sp_head = (static_cast<size_t>(t) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp))
        * static_cast<size_t>(kNcDsaHeads) + static_cast<size_t>(h);
    split_o[sp_head * 256 + d] = o_tot;
    if (d == 0) {
        split_ml[sp_head * 2 + 0] = m_tot;
        split_ml[sp_head * 2 + 1] = l_tot;
    }
}

// Issue #1346 / #1339: Batched B-row Split-KV merge (`grid = (16, 1, B)`, `block = 256`).
extern "C" __global__ void nc_dsa_mqa_split_merge_batch(
    const float* __restrict__ split_o,    // [B, n_splits, 16, 256] F32
    const float* __restrict__ split_ml,   // [B, n_splits, 16, 2] F32
    uint16_t* __restrict__ out_bf16,      // [B, 4096] BF16
    int n_splits,
    int B
) {
    const int h = blockIdx.x;
    const int t = blockIdx.z;
    const int d = threadIdx.x;
    if (h >= kNcDsaHeads || t >= B) return;
    const size_t row_base = static_cast<size_t>(t) * static_cast<size_t>(n_splits);
    float m_tot = -1.0e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t sp_head = (row_base + static_cast<size_t>(sp)) * static_cast<size_t>(kNcDsaHeads) + static_cast<size_t>(h);
        const float l = split_ml[sp_head * 2 + 1];
        if (l > 0.0f) {
            m_tot = fmaxf(m_tot, split_ml[sp_head * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t sp_head = (row_base + static_cast<size_t>(sp)) * static_cast<size_t>(kNcDsaHeads) + static_cast<size_t>(h);
        const float l = split_ml[sp_head * 2 + 1];
        if (l > 0.0f) {
            const float sc = nc_fast_exp(split_ml[sp_head * 2 + 0] - m_tot);
            l_tot += l * sc;
            o_tot += split_o[sp_head * 256 + d] * sc;
        }
    }
    out_bf16[static_cast<size_t>(t) * 4096 + h * 256 + d] =
        nc_f32_to_bf16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
}

// 16-Head-Fused Tensor Core (`mma.m16n8k16`) INT8 Sparse/Dense MQA Prefill!
// Grid: `B`, Block: `128` (`4` warps). Computes BOTH `QK^T [16, 32]` AND `PV [16, 256]` via
// hardware FP16 Tensor Cores (`10-12x` faster than scalar FMA, `45.8 KiB` SMEM, 0 spills!).
extern "C" __global__ void nc_dsa_mqa_prefill_fused16_int8(
    const float* __restrict__ qkv_raw,    // [B, 4608] F32
    const int8_t* __restrict__ k_cache,   // [max_ctx, 256] I8
    const float* __restrict__ k_scale,    // [max_ctx] F32
    const int8_t* __restrict__ v_cache,   // [max_ctx, 256] I8
    const float* __restrict__ v_scale,    // [max_ctx] F32
    const int* __restrict__ topk_idx,     // nullable; if non-null `[B, 2048]` I32
    uint16_t* __restrict__ out_bf16,      // [B, 4096] BF16
    int pos0,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t_lane = lane & 3; // 0..3

    const int seq_len = pos0 + b + 1;
    const bool use_topk = (topk_idx != nullptr) && (seq_len > kNcDsaTopK);
    const int n_attend = use_topk ? kNcDsaTopK : seq_len;
    const int* tk_row = use_topk ? (topk_idx + static_cast<size_t>(b) * kNcDsaTopK) : nullptr;

    // Shared K/V SMEM (`28.8 KiB` total -> 3 CTAs/SM instead of 2 = +50% occupancy!)
    __shared__ uint16_t s_q[16][264];    //  8,448 B
    __shared__ uint16_t s_kv[32][264];   // 16,896 B (holds K during QK^T, V during PV!)
    __shared__ float s_scores[16][32];   //  2,048 B
    __shared__ uint16_t s_p[16][40];     //  1,280 B
    __shared__ int s_pos[32];            //    128 B
    __shared__ float s_ks[32];           //    128 B
    __shared__ float s_vs[32];           //    128 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // Load Q[16, 256] * attn_scale into FP16 SMEM ONCE
    const float* qb = qkv_raw + static_cast<size_t>(b) * 4608;
    for (int idx = tid; idx < 16 * 256; idx += 128) {
        const int h = idx >> 8;
        const int d = idx & 255;
        s_q[h][d] = nc_f32_to_f16_rn(qb[idx] * kNcDsaAttnScale);
    }
    if (tid < 16) {
        s_m[tid] = -1.0e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // Each warp owns 64 output dims (`warp * 64 .. warp * 64 + 63`) = 8 `m16n8` tiles = 32 FP32 regs!
    float acc[8][4] = {};

    for (int base = 0; base < n_attend; base += 32) {
        const int live = min(32, n_attend - base);

        // Cache token indices + per-row INT8 scales for this 32-key tile
        if (tid < 32) {
            if (tid < live) {
                const int p = use_topk ? tk_row[base + tid] : (base + tid);
                s_pos[tid] = p;
                s_ks[tid]  = k_scale[p];
                s_vs[tid]  = v_scale[p] * 128.0f; // x128 prevents FP16 subnormal loss in `s_p`!
            } else {
                s_pos[tid] = 0;
                s_ks[tid]  = 0.0f;
                s_vs[tid]  = 0.0f;
            }
        }
        __syncthreads();

        // Cooperatively load & fast bit-convert 32 INT8 K rows -> FP16 s_kv[32][264] (`uint4` writes!)
        for (int row = warp; row < 32; row += 4) {
            uint4* dst = reinterpret_cast<uint4*>(&s_kv[row][lane * 8]);
            if (row < live) {
                const int pos = s_pos[row];
                const uint2 kv = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
                uint32_t h0, h1, h2, h3;
                nc_i8x4_to_f16x4(kv.x, h0, h1);
                nc_i8x4_to_f16x4(kv.y, h2, h3);
                *dst = make_uint4(h0, h1, h2, h3);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 1. QK^T: [16, 256] x [32, 256]^T -> s_scores[16][32] via 16 `mma.m16n8k16` per warp!
        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            const int k_row_base = warp * 8;
            #pragma unroll
            for (int ks = 0; ks < 256; ks += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                const void* pa = &s_q[lane & 15][ks + ((lane >> 4) * 8)];
                const void* pb = &s_kv[k_row_base + (lane & 7)][ks + (((lane >> 3) & 1) * 8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pa))) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1)
                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pb))) : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int c_col = k_row_base + 2 * t_lane;
            const float ks0 = s_ks[c_col];
            const float ks1 = s_ks[c_col + 1];
            s_scores[g][c_col]         = c0 * ks0;
            s_scores[g][c_col + 1]     = c1 * ks1;
            s_scores[g + 8][c_col]     = c2 * ks0;
            s_scores[g + 8][c_col + 1] = c3 * ks1;
        }
        __syncthreads();

        // 2. Online Softmax over 16 Q heads + factor `v_scale * 128` into `s_p`, AND load INT8 V -> `s_kv`!
        const float vs_lane = s_vs[lane];
        for (int hi = 0; hi < 4; ++hi) {
            const int h = warp * 4 + hi;
            const float sc = (lane < live) ? s_scores[h][lane] : -1.0e30f;
            const float tile_m = nc_warp_max(sc);
            const float old_m = s_m[h];
            const float new_m = fmaxf(old_m, tile_m);
            const float alpha = nc_fast_exp(old_m - new_m);
            const float p = (lane < live) ? nc_fast_exp(sc - new_m) : 0.0f;
            const float tile_l = nc_warp_sum(p);
            s_p[h][lane] = nc_f32_to_f16_rn(p * vs_lane);
            if (lane == 0) {
                s_m[h] = new_m;
                s_l[h] = s_l[h] * alpha + tile_l;
                s_alpha[h] = alpha;
            }
        }
        for (int row = warp; row < 32; row += 4) {
            uint4* dst = reinterpret_cast<uint4*>(&s_kv[row][lane * 8]);
            if (row < live) {
                const int pos = s_pos[row];
                const uint2 vv = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
                uint32_t h0, h1, h2, h3;
                nc_i8x4_to_f16x4(vv.x, h0, h1);
                nc_i8x4_to_f16x4(vv.y, h2, h3);
                *dst = make_uint4(h0, h1, h2, h3);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Rescale accumulators by alpha[row]
        const float a_r0 = s_alpha[g];
        const float a_r1 = s_alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= a_r0;
            acc[nt][1] *= a_r0;
            acc[nt][2] *= a_r1;
            acc[nt][3] *= a_r1;
        }

        // 3. PV: [16, 32] x [32, 256] -> acc[8][4] via 2 k-steps x 8 n-tiles `mma.m16n8k16`!
        const int d_warp_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned p0, p1, p2, p3;
            const void* pp = &s_p[lane & 15][ks + ((lane >> 4) * 8)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pp))) : "memory");
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                unsigned v0, v1;
                const void* pv = &s_kv[ks + (lane & 15)][d_warp_base + nt * 8];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(v0), "=r"(v1)
                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pv))) : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(v0), "r"(v1));
            }
        }
        __syncthreads();
    }

    // Store normalized BF16 output `[16, 256]` (dividing by 128 to cancel the `s_vs * 128` scale!)
    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / (s_l[g] * 128.0f)) : 0.0f;
    const float inv_l1 = (s_l[g + 8] > 0.0f) ? (1.0f / (s_l[g + 8] * 128.0f)) : 0.0f;
    uint16_t* dst = out_bf16 + static_cast<size_t>(b) * 4096;
    const int d_warp_base = warp * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = d_warp_base + nt * 8 + 2 * t_lane;
        dst[g * 256 + c0]         = nc_f32_to_bf16_rn(acc[nt][0] * inv_l0);
        dst[g * 256 + c0 + 1]     = nc_f32_to_bf16_rn(acc[nt][1] * inv_l0);
        dst[(g + 8) * 256 + c0]     = nc_f32_to_bf16_rn(acc[nt][2] * inv_l1);
        dst[(g + 8) * 256 + c0 + 1] = nc_f32_to_bf16_rn(acc[nt][3] * inv_l1);
    }
}

// ============================================================================
// 12. Stage 4B: Blackwell `sm_120a` `mxf4nvf4.m16n8k64` Tensor Core Prefill
//     (Dense NVFP4 GEMM + Wave-Grouped Routed MoE W1/W2 + Bucketing + MTP KV)
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define NC_HAS_SM120_BLOCKSCALE NC_SSOT_SM120_BLOCKSCALE_ON_1501
#else
#define NC_HAS_SM120_BLOCKSCALE NC_SSOT_SM120_BLOCKSCALE_OFF_1501
#endif

__device__ __forceinline__ uint32_t nc_smem_u32_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void nc_cp_async16_cg(void* smem_dst, const void* gmem_src, bool pred) {
    const uint32_t dst = nc_smem_u32_ptr(smem_dst);
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.u32 p, %2, 0;\n\t"
        "@p cp.async.cg.shared.global [%0], [%1], 16;\n\t"
        "@!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n\t"
        "}\n"
        :: "r"(dst), "l"(gmem_src), "r"(static_cast<int>(pred)) : "memory");
}

__device__ __forceinline__ void nc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void nc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void nc_ldsm_x4_b16(
    unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(nc_smem_u32_ptr(p)) : "memory");
}

__device__ __forceinline__ uint32_t nc_interleave_nvfp4_sub_sel(
    uint32_t lo32, uint32_t hi32, uint32_t prmt_sel
) {
    const uint32_t p = __byte_perm(lo32, hi32, prmt_sel);
    return (p & 0xF00FF00Fu) | ((p << 4) & 0x0F000F00u) | ((p >> 4) & 0x00F000F0u);
}

__device__ __forceinline__ uint32_t nc_sanitize_ue4m3x4(uint32_t raw) {
    const uint32_t v = raw & 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ uint8_t nc_f32_to_ue4m3_byte(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %1, %1; mov.b16 %0, t; }\n"
        : "=h"(packed) : "f"(v));
    uint8_t b = static_cast<uint8_t>(packed & 0x7Fu);
    return (b == 0x7Fu) ? 0x7Eu : b;
#else
    if (v < 0.001953125f) return 0u;
    uint32_t bits = __float_as_uint(v);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    int e4 = exp + 7;
    if (e4 <= 0) {
        int m = __float2int_rn(v * 512.0f);
        return static_cast<uint8_t>(max(0, min(7, m)));
    }
    if (e4 >= 15) return 0x7Eu;
    int m = static_cast<int>((mant + 0x80000u) >> 20);
    if (m >= 8) { m = 0; ++e4; if (e4 >= 15) return 0x7Eu; }
    return static_cast<uint8_t>((e4 << 3) | m);
#endif
}

__device__ __forceinline__ uint2 nc_pack_e2m1_subblock16_tc(const float (&x)[16], float inv) {
    uint32_t w0 = 0u, w1 = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
    auto q4 = [](float v) -> uint32_t {
        uint32_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint32_t mag = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                       (a < 1.75f) ? 3u : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u :
                       (a < 5.0f)  ? 6u : 7u;
        return s | mag;
    };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b0 = q4(x[j] * inv) | (q4(x[j + 8] * inv) << 4);
        uint32_t b1 = q4(x[j + 4] * inv) | (q4(x[j + 12] * inv) << 4);
        w0 |= b0 << (8 * j);
        w1 |= b1 << (8 * j);
    }
#endif
    return make_uint2(w0, w1);
}

__device__ __forceinline__ void nc_mma_nvfp4_m16n8k64(
    float (&c)[4],
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    unsigned sfa, unsigned sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr unsigned short kId = leansonic::verified::kMmaZeroScaleIdx1501;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Quantizes `[B, K]` BF16 (or F32 when `src_stride_elems < 0`) activations into 1-term `mxf4nvf4`
// TC sub-block layout (`out_codes [B, K/2]`, `out_sc [B, K/64]` uint32, `out_gs [B]` f32).
// Grid: `B`, Block: `256` (8 warps). Handles ANY `K % 64 == 0`.
extern "C" __global__ void nc_quant_act_nvfp4_1term(
    const void* __restrict__ x_src,     // BF16 [B, stride] or F32 [B, stride] + col_offset
    uint2* __restrict__ out_codes,      // [B, K / 16] uint2 (each = 16 E2M1 in TC sub-block layout)
    uint32_t* __restrict__ out_sc,      // [B, K / 64] uint32 (4 UE4M3 bytes)
    float* __restrict__ out_gs,         // [B] F32
    int B,
    int K,
    int src_stride,                     // positive => BF16 stride, negative => F32 stride (-src_stride)
    int src_col_offset
) {
    const int r = blockIdx.x;
    if (r >= B) return;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_f32 = (src_stride < 0);
    const int stride = is_f32 ? -src_stride : src_stride;
    const int nb = K >> 4;   // number of 16-elem sub-blocks
    const int n64 = K >> 6;  // number of 64-elem K-stages

    const uint16_t* row_bf16 = reinterpret_cast<const uint16_t*>(x_src) + static_cast<size_t>(r) * stride + src_col_offset;
    const float* row_f32 = reinterpret_cast<const float*>(x_src) + static_cast<size_t>(r) * stride + src_col_offset;

    float amax = 0.0f;
    for (int idx = tid; idx < K; idx += 256) {
        const float v = is_f32 ? row_f32[idx] : nc_bf16_to_f32(row_bf16[idx]);
        amax = fmaxf(amax, fabsf(v));
    }
    amax = nc_warp_max(amax);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = amax;
    __syncthreads();
    float gmax = (lane < 8) ? s_wm[lane] : 0.0f;
    gmax = nc_warp_max(gmax);
    if (tid == 0) s_wm[0] = gmax;
    __syncthreads();
    gmax = s_wm[0];

    const float g_tok = gmax * (1.0f / 2688.0f);
    if (tid == 0) out_gs[r] = g_tok;
    const float inv_g = (gmax > 0.0f) ? (1.0f / g_tok) : 0.0f;

    uint2* dst_c = out_codes + static_cast<size_t>(r) * nb;
    uint32_t* dst_s = out_sc + static_cast<size_t>(r) * n64;

    for (int base_b = 0; base_b < nb; base_b += 256) {
        const int sb = base_b + tid;
        uint32_t sb_u = 0u;
        if (sb < nb) {
            float x[16];
            float bm = 0.0f;
            const int c0 = sb * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = is_f32 ? row_f32[c0 + j] : nc_bf16_to_f32(row_bf16[c0 + j]);
                x[j] = v;
                bm = fmaxf(bm, fabsf(v));
            }
            const uint8_t sc_b = nc_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
            const float sd = nc_ue4m3_to_f32(sc_b) * g_tok;
            const float inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
            dst_c[sb] = nc_pack_e2m1_subblock16_tc(x, inv);
            sb_u = sc_b;
        }
        uint32_t p4 = sb_u | (__shfl_xor_sync(0xFFFFFFFFu, sb_u, 1) << 8);
        p4 |= __shfl_xor_sync(0xFFFFFFFFu, p4, 2) << 16;
        if (sb < nb && (lane & 3) == 0) {
            dst_s[sb >> 2] = p4;
        }
    }
}

// Native `sm_120a` `mxf4nvf4.m16n8k64` Dense NVFP4 Tensor Core GEMM (`128 x 128` tile, 2-stage
// `cp.async.cg` overlapped SMEM `23.5 KiB` -> 2x weight reuse & zero load-to-MMA stalls!).
// Grid: `(ceil(M / 128), ceil(B / 128))`, Block: `256` (`8` warps = `4` row-warps x `2` tok-warps).
extern "C" __global__ void nc_nvfp4_tc_gemm_128x64(
    const uint8_t* __restrict__ w_data,    // [M, K/2]
    const uint8_t* __restrict__ w_scale,   // [M, K/16] (full-rate UE4M3)
    const float* __restrict__ w_scale2,    // [M] F32
    const uint8_t* __restrict__ x_codes,   // [B, K/2] (TC sub-block layout)
    const uint32_t* __restrict__ x_sc,     // [B, K/64] U32
    const float* __restrict__ x_gs,        // [B] F32
    void* __restrict__ out_raw,            // [B, M] F32 or BF16
    int M,
    int K,
    int B,
    int out_mode
) {
    const int m0 = blockIdx.x * 128;
    const int n0 = blockIdx.y * 128;
    if (m0 >= M || n0 >= B) return;
    const int live_m = min(128, M - m0);
    const int live_n = min(128, B - n0);

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wr = warp >> 1;    // 0..3 (4 x 32 = 128 rows)
    const int wt = warp & 1;     // 0..1 (2 x 64 = 128 tokens!)
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ uint4 s_w[2][128][2];     // 8,192 B
    __shared__ uint4 s_x[2][128][2];     // 8,192 B
    __shared__ uint32_t s_wsc[2][128];   // 1,024 B
    __shared__ uint32_t s_xsc[2][128];   // 1,024 B

    const int n_stages = K >> 6;
    const int w_row_u4 = K >> 5;
    const int w_sc_u32 = K >> 6;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_data);
    const uint32_t* ws4 = reinterpret_cast<const uint32_t*>(w_scale);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_codes);

    const int r128 = tid >> 1; // 0..127
    const int c2 = tid & 1;    // 0..1

    auto issue_stage = [&](int st, int ks) {
        nc_cp_async16_cg(
            &s_w[st][r128][c2 ^ ((r128 >> 2) & 1)],
            w4 + static_cast<size_t>(m0 + min(r128, live_m - 1)) * w_row_u4 + ks * 2 + c2,
            r128 < live_m);
        nc_cp_async16_cg(
            &s_x[st][r128][c2 ^ ((r128 >> 1) & 1)],
            x4 + static_cast<size_t>(n0 + min(r128, live_n - 1)) * w_row_u4 + ks * 2 + c2,
            r128 < live_n);
        nc_cp_async_commit();
        if (tid < 128) {
            const uint32_t raw_ws = (tid < live_m)
                ? *reinterpret_cast<const uint32_t*>(w_scale + nc_swizzle_sc_off(m0 + tid, ks * 4, w_sc_u32))
                : 0u;
            s_wsc[st][tid] = nc_sanitize_ue4m3x4(raw_ws);
        } else {
            const int xr = tid - 128;
            s_xsc[st][xr] = (xr < live_n) ? nc_sanitize_ue4m3x4(x_sc[static_cast<size_t>(n0 + xr) * w_sc_u32 + ks]) : 0u;
        }
    };

    float acc[2][8][4] = {};
    issue_stage(0, 0);

    for (int ks = 0; ks < n_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < n_stages) {
            issue_stage(nxt, ks + 1);
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        if (wt * 64 < live_n) {
            unsigned wa[2][4];
            unsigned wsfa[2];
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                const int r_base = wr * 32 + rm * 16;
                const int lr_w = r_base + (lane & 15);
                const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
                unsigned u0, u1, u2, u3;
                nc_ldsm_x4_b16(u0, u1, u2, u3, &s_w[cur][lr_w][col_w]);
                wa[rm][0] = nc_interleave_nvfp4_sub_sel(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1), prmt_ldsm);
                wa[rm][1] = nc_interleave_nvfp4_sub_sel(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1), prmt_ldsm);
                wa[rm][2] = nc_interleave_nvfp4_sub_sel(u2, __shfl_xor_sync(0xFFFFFFFFu, u2, 1), prmt_ldsm);
                wa[rm][3] = nc_interleave_nvfp4_sub_sel(u3, __shfl_xor_sync(0xFFFFFFFFu, u3, 1), prmt_ldsm);
                wsfa[rm] = s_wsc[cur][r_base + sfa_row];
            }

            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                const int c_base = wt * 64 + nt * 8;
                if (c_base < live_n) {
                    const int lr_x = c_base + (lane & 7) + ((lane >> 4) << 3);
                    const int col_x = ((lane >> 3) & 1) ^ ((lr_x >> 1) & 1);
                    unsigned b00, b01, b10, b11;
                    nc_ldsm_x4_b16(b00, b01, b10, b11, &s_x[cur][lr_x][col_x]);
                    const uint32_t xsc0 = s_xsc[cur][c_base + g];
                    #pragma unroll
                    for (int rm = 0; rm < 2; ++rm) {
                        nc_mma_nvfp4_m16n8k64(acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b00, b01, wsfa[rm], xsc0);
                    }
                    if (c_base + 8 < live_n) {
                        const uint32_t xsc1 = s_xsc[cur][c_base + 8 + g];
                        #pragma unroll
                        for (int rm = 0; rm < 2; ++rm) {
                            nc_mma_nvfp4_m16n8k64(acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b10, b11, wsfa[rm], xsc1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: apply `w_scale2[row] * x_gs[tok]` and store in `[B, M]` row-major!
    #pragma unroll
    for (int rm = 0; rm < 2; ++rm) {
        const int r0 = m0 + wr * 32 + rm * 16 + g;
        const int r1 = r0 + 8;
        const float ws0 = (r0 < M) ? w_scale2[r0] : 0.0f;
        const float ws1 = (r1 < M) ? w_scale2[r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = n0 + wt * 64 + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            const float xg0 = (c0 < B) ? x_gs[c0] : 0.0f;
            const float xg1 = (c1 < B) ? x_gs[c1] : 0.0f;

            auto write_elem = [&](int c, int r, float v) {
                if (c >= B || r >= M) return;
                const size_t idx = static_cast<size_t>(c) * M + r;
                if (out_mode == 0) {
                    reinterpret_cast<float*>(out_raw)[idx] = v;
                } else if (out_mode == 1) {
                    reinterpret_cast<float*>(out_raw)[idx] += v;
                } else if (out_mode == 2) {
                    reinterpret_cast<uint16_t*>(out_raw)[idx] = nc_f32_to_bf16_rn(v);
                } else {
                    reinterpret_cast<uint16_t*>(out_raw)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(v));
                }
            };
            write_elem(c0, r0, acc[rm][nt][0] * ws0 * xg0);
            write_elem(c1, r0, acc[rm][nt][1] * ws0 * xg1);
            write_elem(c0, r1, acc[rm][nt][2] * ws1 * xg0);
            write_elem(c1, r1, acc[rm][nt][3] * ws1 * xg1);
        }
    }
}

// ============================================================================
// 12b. Expert Bucketing & Wave-Grouped Algebraic Half-Rate NVFP4 MoE TC Prefill
// ============================================================================

extern "C" __global__ void nc_moe_bucket_count(
    const int* __restrict__ top_ids, // [B * 10] I32
    int* __restrict__ exp_counts,    // [512] I32 (zeroed before launch)
    int n_pairs
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const int e = top_ids[i];
    if (e >= 0 && e < kNcMoeExperts) {
        atomicAdd(&exp_counts[e], 1);
    }
}

extern "C" __global__ void nc_moe_bucket_scatter(
    const int* __restrict__ top_ids,     // [B * 10] I32
    const float* __restrict__ top_w,     // [B * 10] F32
    int* __restrict__ exp_cursors,       // [512] I32 (initialized to exp_offsets[0..511])
    int* __restrict__ sorted_tok_idx,    // [B * 10] I32
    float* __restrict__ sorted_top_w,    // [B * 10] F32
    int n_pairs
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const int e = top_ids[i];
    if (e < 0 || e >= kNcMoeExperts) return;
    const int dst = atomicAdd(&exp_cursors[e], 1);
    sorted_tok_idx[dst] = i / kNcMoeTopK;
    sorted_top_w[dst] = top_w[i];
}

// Gather `latent_in[sorted_tok_idx[global_pair]]` (`[768]` F32) for a contiguous wave of pairs
// and quantize directly into 1-term `mxf4nvf4` TC activation layout (`grid = n_wave_pairs`, `block = 64`).
extern "C" __global__ void nc_moe_gather_quant_wave_nvfp4(
    const float* __restrict__ latent_in,     // [B_macro, 768] F32
    const int* __restrict__ sorted_tok_idx,  // [B_macro * 10] I32
    const int* __restrict__ wave_global_pos, // [n_wave_pairs] I32 (global index into sorted_tok_idx)
    uint2* __restrict__ out_codes,           // [n_wave_pairs, 48] uint2
    uint32_t* __restrict__ out_sc,           // [n_wave_pairs, 12] U32
    float* __restrict__ out_gs,              // [n_wave_pairs] F32
    int n_wave_pairs
) {
    const int p = blockIdx.x;
    if (p >= n_wave_pairs) return;
    const int tid = threadIdx.x; // 0..63 (48 sub-blocks of 16 = 768!)
    const int lane = tid & 31;
    const int tok = sorted_tok_idx[wave_global_pos[p]];
    const float* src = latent_in + static_cast<size_t>(tok) * kNcMoeLatentDim;

    float x[16];
    float bm = 0.0f;
    if (tid < 48) {
        const int c0 = tid * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = src[c0 + j];
            x[j] = v;
            bm = fmaxf(bm, fabsf(v));
        }
    }
    float wm = nc_warp_max(bm);
    __shared__ float s_wm[2];
    if (lane == 0) s_wm[tid >> 5] = wm;
    __syncthreads();
    const float gmax = fmaxf(s_wm[0], s_wm[1]);
    const float g_tok = gmax * (1.0f / 2688.0f);
    if (tid == 0) out_gs[p] = g_tok;
    const float inv_g = (gmax > 0.0f) ? (1.0f / g_tok) : 0.0f;

    uint32_t sb_u = 0u;
    if (tid < 48) {
        const uint8_t sc_b = nc_f32_to_ue4m3_byte(bm * inv_g * (1.0f / 6.0f));
        const float sd = nc_ue4m3_to_f32(sc_b) * g_tok;
        const float inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
        out_codes[static_cast<size_t>(p) * 48 + tid] = nc_pack_e2m1_subblock16_tc(x, inv);
        sb_u = sc_b;
    }
    uint32_t p4 = sb_u | (__shfl_xor_sync(0xFFFFFFFFu, sb_u, 1) << 8);
    p4 |= __shfl_xor_sync(0xFFFFFFFFu, p4, 2) << 16;
    if (tid < 48 && (lane & 3) == 0) {
        out_sc[static_cast<size_t>(p) * 12 + (tid >> 2)] = p4;
    }
}

// Descriptor for one 64-token tile in a wave-grouped MoE TC launch (16 bytes).
struct NcMoeWaveTileDesc {
    int local_slot;     // expert slot in `w_data` (`0..cap_slots-1` or `0..wave_exp-1`)
    int wave_pair_base; // offset into `wave_x_codes` / `wave_mid_bf16`
    int global_pair_base; // offset into `sorted_tok_idx` / `sorted_top_w`
    int live_n;         // `1..64` live tokens in this tile
};

// Wave-Grouped Half-Rate NVFP4 MoE W1 (`[4096, 768]`) + `clamped_relu2_16` -> `wave_mid_bf16`.
// Grid: `(4096 / 128 = 32, n_tiles)`, Block: `256` (8 warps, `13.5 KiB` SMEM, 0 spills!).
extern "C" __global__ void nc_moe_grouped_w1_tc(
    const uint8_t* __restrict__ w1_data,   // [slots, 4096, 384]
    const uint8_t* __restrict__ w1_scale,  // [slots, 4096, 24] (half-rate: 1 UE4M3 / 32 elems!)
    const float* __restrict__ w1_scale2,   // [slots] F32
    const uint8_t* __restrict__ x_codes,   // [n_wave_pairs, 384]
    const uint32_t* __restrict__ x_sc,     // [n_wave_pairs, 12] U32
    const float* __restrict__ x_gs,        // [n_wave_pairs] F32
    const NcMoeWaveTileDesc* __restrict__ tiles, // [n_tiles]
    uint16_t* __restrict__ mid_bf16        // [n_wave_pairs, 4096] BF16
) {
    const NcMoeWaveTileDesc td = tiles[blockIdx.y];
    const int m0 = blockIdx.x * 128;
    const int live_n = td.live_n;
    const int wbase = td.wave_pair_base;
    const int slot = td.local_slot;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;
    const int wt = warp & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ uint4 s_w[2][128][2];
    __shared__ uint4 s_x[2][64][2];
    __shared__ uint32_t s_wsc[2][128];
    __shared__ uint32_t s_xsc[2][64];

    constexpr int kStages = leansonic::verified::kNcMoeW1Stages1501; // 768 / 64 = 12
    const uint4* w4 = reinterpret_cast<const uint4*>(
        w1_data + (static_cast<size_t>(slot) * kNcMoeHiddenDim + m0) * 384);
    const uint16_t* ws16 = reinterpret_cast<const uint16_t*>(
        w1_scale + (static_cast<size_t>(slot) * kNcMoeHiddenDim + m0) * 24);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_codes + static_cast<size_t>(wbase) * 384);
    const uint32_t* xs4 = x_sc + static_cast<size_t>(wbase) * 12;

    const int w_r = tid >> 1;
    const int w_c = tid & 1;

    auto issue_stage = [&](int st, int ks) {
        nc_cp_async16_cg(
            &s_w[st][w_r][w_c ^ ((w_r >> 2) & 1)],
            w4 + static_cast<size_t>(w_r) * 24 + ks * 2 + w_c,
            true);
        if (tid < 128) {
            const int xr = tid >> 1;
            const int xc = tid & 1;
            nc_cp_async16_cg(
                &s_x[st][xr][xc ^ ((xr >> 1) & 1)],
                x4 + static_cast<size_t>(min(xr, live_n - 1)) * 24 + ks * 2 + xc,
                xr < live_n);
        }
        nc_cp_async_commit();
        if (tid < 128) {
            // Half-rate scale: 2 UE4M3 bytes `(s0, s1)` -> duplicate to `(s0, s0, s1, s1)` for 4X mxf4nvf4!
            const uint32_t pair2 = static_cast<uint32_t>(ws16[static_cast<size_t>(tid) * 12 + ks]);
            const uint32_t s0 = pair2 & 0xFFu;
            const uint32_t s1 = (pair2 >> 8) & 0xFFu;
            s_wsc[st][tid] = nc_sanitize_ue4m3x4(s0 | (s0 << 8) | (s1 << 16) | (s1 << 24));
        } else if (tid < 192) {
            const int xr = tid - 128;
            s_xsc[st][xr] = (xr < live_n) ? nc_sanitize_ue4m3x4(xs4[static_cast<size_t>(xr) * 12 + ks]) : 0u;
        }
    };

    float acc[2][4][4] = {};
    issue_stage(0, 0);

    #pragma unroll 1
    for (int ks = 0; ks < kStages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < kStages) {
            issue_stage(nxt, ks + 1);
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned wa[2][4];
        unsigned wsfa[2];
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            const int r_base = wr * 32 + rm * 16;
            const int lr_w = r_base + (lane & 15);
            const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
            unsigned u0, u1, u2, u3;
            nc_ldsm_x4_b16(u0, u1, u2, u3, &s_w[cur][lr_w][col_w]);
            wa[rm][0] = nc_interleave_nvfp4_sub_sel(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1), prmt_ldsm);
            wa[rm][1] = nc_interleave_nvfp4_sub_sel(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1), prmt_ldsm);
            wa[rm][2] = nc_interleave_nvfp4_sub_sel(u2, __shfl_xor_sync(0xFFFFFFFFu, u2, 1), prmt_ldsm);
            wa[rm][3] = nc_interleave_nvfp4_sub_sel(u3, __shfl_xor_sync(0xFFFFFFFFu, u3, 1), prmt_ldsm);
            wsfa[rm] = s_wsc[cur][r_base + sfa_row];
        }
        #pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
            const int c_base = wt * 32 + nt * 8;
            if (c_base < live_n) {
                const int lr_x = c_base + (lane & 7) + ((lane >> 4) << 3);
                const int col_x = ((lane >> 3) & 1) ^ ((lr_x >> 1) & 1);
                unsigned b00, b01, b10, b11;
                nc_ldsm_x4_b16(b00, b01, b10, b11, &s_x[cur][lr_x][col_x]);
                const uint32_t xsc0 = s_xsc[cur][c_base + g];
                #pragma unroll
                for (int rm = 0; rm < 2; ++rm) {
                    nc_mma_nvfp4_m16n8k64(acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b00, b01, wsfa[rm], xsc0);
                }
                if (c_base + 8 < live_n) {
                    const uint32_t xsc1 = s_xsc[cur][c_base + 8 + g];
                    #pragma unroll
                    for (int rm = 0; rm < 2; ++rm) {
                        nc_mma_nvfp4_m16n8k64(acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b10, b11, wsfa[rm], xsc1);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float ws2 = w1_scale2[slot];
    #pragma unroll
    for (int rm = 0; rm < 2; ++rm) {
        const int r0 = m0 + wr * 32 + rm * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = wt * 32 + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < live_n) {
                const float sc0 = ws2 * x_gs[wbase + c0];
                mid_bf16[static_cast<size_t>(wbase + c0) * kNcMoeHiddenDim + r0] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(acc[rm][nt][0] * sc0));
                mid_bf16[static_cast<size_t>(wbase + c0) * kNcMoeHiddenDim + r1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(acc[rm][nt][2] * sc0));
            }
            if (c1 < live_n) {
                const float sc1 = ws2 * x_gs[wbase + c1];
                mid_bf16[static_cast<size_t>(wbase + c1) * kNcMoeHiddenDim + r0] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(acc[rm][nt][1] * sc1));
                mid_bf16[static_cast<size_t>(wbase + c1) * kNcMoeHiddenDim + r1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(acc[rm][nt][3] * sc1));
            }
        }
    }
}

// Wave-Grouped Half-Rate NVFP4 MoE W2 (`[768, 4096]`) -> scatter `atomicAdd` into `latent_out_f32 [B_macro, 768]`.
// Grid: `(768 / 128 = 6, n_tiles)`, Block: `256` (8 warps, `13.5 KiB` SMEM, 0 spills!).
extern "C" __global__ void nc_moe_grouped_w2_tc(
    const uint8_t* __restrict__ w2_data,     // [slots, 768, 2048]
    const uint8_t* __restrict__ w2_scale,    // [slots, 768, 128] (half-rate: 1 UE4M3 / 32 elems!)
    const float* __restrict__ w2_scale2,     // [slots] F32
    const uint8_t* __restrict__ mid_codes,   // [n_wave_pairs, 2048]
    const uint32_t* __restrict__ mid_sc,     // [n_wave_pairs, 64] U32
    const float* __restrict__ mid_gs,        // [n_wave_pairs] F32
    const int* __restrict__ sorted_tok_idx,  // [B_macro * 10] I32
    const float* __restrict__ sorted_top_w,  // [B_macro * 10] F32
    const NcMoeWaveTileDesc* __restrict__ tiles, // [n_tiles]
    float* __restrict__ latent_out_f32       // [B_macro, 768] F32
) {
    const NcMoeWaveTileDesc td = tiles[blockIdx.y];
    const int m0 = blockIdx.x * 128;
    const int live_n = td.live_n;
    const int wbase = td.wave_pair_base;
    const int gbase = td.global_pair_base;
    const int slot = td.local_slot;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;
    const int wt = warp & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const uint32_t prmt_ldsm = (t & 1) ? 0x3726u : 0x5140u;

    __shared__ uint4 s_w[2][128][2];
    __shared__ uint4 s_x[2][64][2];
    __shared__ uint32_t s_wsc[2][128];
    __shared__ uint32_t s_xsc[2][64];

    constexpr int kStages = leansonic::verified::kNcMoeW2Stages1501; // 4096 / 64 = 64
    const uint4* w4 = reinterpret_cast<const uint4*>(
        w2_data + (static_cast<size_t>(slot) * kNcMoeLatentDim + m0) * 2048);
    const uint16_t* ws16 = reinterpret_cast<const uint16_t*>(
        w2_scale + (static_cast<size_t>(slot) * kNcMoeLatentDim + m0) * 128);
    const uint4* x4 = reinterpret_cast<const uint4*>(mid_codes + static_cast<size_t>(wbase) * 2048);
    const uint32_t* xs4 = mid_sc + static_cast<size_t>(wbase) * 64;

    const int w_r = tid >> 1;
    const int w_c = tid & 1;

    auto issue_stage = [&](int st, int ks) {
        nc_cp_async16_cg(
            &s_w[st][w_r][w_c ^ ((w_r >> 2) & 1)],
            w4 + static_cast<size_t>(w_r) * 128 + ks * 2 + w_c,
            true);
        if (tid < 128) {
            const int xr = tid >> 1;
            const int xc = tid & 1;
            nc_cp_async16_cg(
                &s_x[st][xr][xc ^ ((xr >> 1) & 1)],
                x4 + static_cast<size_t>(min(xr, live_n - 1)) * 128 + ks * 2 + xc,
                xr < live_n);
        }
        nc_cp_async_commit();
        if (tid < 128) {
            const uint32_t pair2 = static_cast<uint32_t>(ws16[static_cast<size_t>(tid) * 64 + ks]);
            const uint32_t s0 = pair2 & 0xFFu;
            const uint32_t s1 = (pair2 >> 8) & 0xFFu;
            s_wsc[st][tid] = nc_sanitize_ue4m3x4(s0 | (s0 << 8) | (s1 << 16) | (s1 << 24));
        } else if (tid < 192) {
            const int xr = tid - 128;
            s_xsc[st][xr] = (xr < live_n) ? nc_sanitize_ue4m3x4(xs4[static_cast<size_t>(xr) * 64 + ks]) : 0u;
        }
    };

    float acc[2][4][4] = {};
    issue_stage(0, 0);

    #pragma unroll 1
    for (int ks = 0; ks < kStages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < kStages) {
            issue_stage(nxt, ks + 1);
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned wa[2][4];
        unsigned wsfa[2];
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            const int r_base = wr * 32 + rm * 16;
            const int lr_w = r_base + (lane & 15);
            const int col_w = (lane >> 4) ^ ((lr_w >> 2) & 1);
            unsigned u0, u1, u2, u3;
            nc_ldsm_x4_b16(u0, u1, u2, u3, &s_w[cur][lr_w][col_w]);
            wa[rm][0] = nc_interleave_nvfp4_sub_sel(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1), prmt_ldsm);
            wa[rm][1] = nc_interleave_nvfp4_sub_sel(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1), prmt_ldsm);
            wa[rm][2] = nc_interleave_nvfp4_sub_sel(u2, __shfl_xor_sync(0xFFFFFFFFu, u2, 1), prmt_ldsm);
            wa[rm][3] = nc_interleave_nvfp4_sub_sel(u3, __shfl_xor_sync(0xFFFFFFFFu, u3, 1), prmt_ldsm);
            wsfa[rm] = s_wsc[cur][r_base + sfa_row];
        }
        #pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
            const int c_base = wt * 32 + nt * 8;
            if (c_base < live_n) {
                const int lr_x = c_base + (lane & 7) + ((lane >> 4) << 3);
                const int col_x = ((lane >> 3) & 1) ^ ((lr_x >> 1) & 1);
                unsigned b00, b01, b10, b11;
                nc_ldsm_x4_b16(b00, b01, b10, b11, &s_x[cur][lr_x][col_x]);
                const uint32_t xsc0 = s_xsc[cur][c_base + g];
                #pragma unroll
                for (int rm = 0; rm < 2; ++rm) {
                    nc_mma_nvfp4_m16n8k64(acc[rm][nt], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b00, b01, wsfa[rm], xsc0);
                }
                if (c_base + 8 < live_n) {
                    const uint32_t xsc1 = s_xsc[cur][c_base + 8 + g];
                    #pragma unroll
                    for (int rm = 0; rm < 2; ++rm) {
                        nc_mma_nvfp4_m16n8k64(acc[rm][nt + 1], wa[rm][0], wa[rm][1], wa[rm][2], wa[rm][3], b10, b11, wsfa[rm], xsc1);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float ws2 = w2_scale2[slot];
    #pragma unroll
    for (int rm = 0; rm < 2; ++rm) {
        const int r0 = m0 + wr * 32 + rm * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = wt * 32 + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < live_n) {
                const int tok0 = sorted_tok_idx[gbase + c0];
                const float sc0 = ws2 * mid_gs[wbase + c0] * sorted_top_w[gbase + c0];
                atomicAdd(&latent_out_f32[static_cast<size_t>(tok0) * kNcMoeLatentDim + r0], acc[rm][nt][0] * sc0);
                atomicAdd(&latent_out_f32[static_cast<size_t>(tok0) * kNcMoeLatentDim + r1], acc[rm][nt][2] * sc0);
            }
            if (c1 < live_n) {
                const int tok1 = sorted_tok_idx[gbase + c1];
                const float sc1 = ws2 * mid_gs[wbase + c1] * sorted_top_w[gbase + c1];
                atomicAdd(&latent_out_f32[static_cast<size_t>(tok1) * kNcMoeLatentDim + r0], acc[rm][nt][1] * sc1);
                atomicAdd(&latent_out_f32[static_cast<size_t>(tok1) * kNcMoeLatentDim + r1], acc[rm][nt][3] * sc1);
            }
        }
    }
}

// RMSNorm(768) F32 `[B, 768]` -> BF16 `[B, 768]` (`grid = B`, `block = 256`).
extern "C" __global__ void nc_rmsnorm_768_f32_to_bf16_batch(
    const float* __restrict__ src_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst_bf16,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* src = src_f32 + static_cast<size_t>(b) * kNcMoeLatentDim;
    const float v0 = src[tid];
    const float v1 = src[tid + 256];
    const float v2 = src[tid + 512];
    float sq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / 768.0f) + eps);
    uint16_t* dst = dst_bf16 + static_cast<size_t>(b) * kNcMoeLatentDim;
    dst[tid]       = nc_f32_to_bf16_rn(v0 * inv * nc_bf16_to_f32(norm_w[tid]));
    dst[tid + 256] = nc_f32_to_bf16_rn(v1 * inv * nc_bf16_to_f32(norm_w[tid + 256]));
    dst[tid + 512] = nc_f32_to_bf16_rn(v2 * inv * nc_bf16_to_f32(norm_w[tid + 512]));
}

// Extract cols `[512..1280)` (`latent_in [B, 768]`) from `gate_down [B, 1280]` F32 (`grid = (3, B)`, `block = 256`).
extern "C" __global__ void nc_extract_latent_in_batch(
    const float* __restrict__ gate_down, // [B, 1280] F32
    float* __restrict__ latent_in,       // [B, 768] F32
    int B
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || d >= kNcMoeLatentDim) return;
    latent_in[static_cast<size_t>(b) * kNcMoeLatentDim + d] =
        gate_down[static_cast<size_t>(b) * 1280 + kNcMoeExperts + d];
}

// Batched MTP Concat + RMSNorm for fast KV-only prefill sync (`grid = B`, `block = 256`).
extern "C" __global__ void nc_mtp_concat_norm_batch(
    const void* __restrict__ h_src,        // [B, 3072] F32 or BF16
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    const uint32_t* __restrict__ tok_ids,  // [B] U32
    const uint16_t* __restrict__ norm_h,   // [3072] BF16
    const uint16_t* __restrict__ norm_e,   // [3072] BF16
    uint16_t* __restrict__ out_concat,     // [B, 6144] BF16
    float eps,
    int e_first,
    int h_is_bf16,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t tok = static_cast<uint64_t>(tok_ids[b]);
    const uint16_t* e_row = tok_embd + tok * kNcDim;
    const float* h_f32 = reinterpret_cast<const float*>(h_src) + static_cast<size_t>(b) * kNcDim;
    const uint16_t* h_bf = reinterpret_cast<const uint16_t*>(h_src) + static_cast<size_t>(b) * kNcDim;

    float hv[12], ev[12];
    float sq_h = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        hv[i] = h_is_bf16 ? nc_bf16_to_f32(h_bf[d]) : h_f32[d];
        ev[i] = nc_bf16_to_f32(e_row[d]);
        sq_h = fmaf(hv[i], hv[i], sq_h);
        sq_e = fmaf(ev[i], ev[i], sq_e);
    }
    sq_h = nc_warp_sum(sq_h);
    sq_e = nc_warp_sum(sq_e);
    __shared__ float sm_h[8], sm_e[8];
    if (lane == 0) {
        sm_h[warp] = sq_h;
        sm_e[warp] = sq_e;
    }
    __syncthreads();
    float th = (lane < 8) ? sm_h[lane] : 0.0f;
    float te = (lane < 8) ? sm_e[lane] : 0.0f;
    const float inv_h = rsqrtf(nc_warp_sum(th) * (1.0f / 3072.0f) + eps);
    const float inv_e = rsqrtf(nc_warp_sum(te) * (1.0f / 3072.0f) + eps);

    uint16_t* dst = out_concat + static_cast<size_t>(b) * (2 * kNcDim);
    uint16_t* dst_e = e_first ? dst : (dst + kNcDim);
    uint16_t* dst_h = e_first ? (dst + kNcDim) : dst;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        dst_e[d] = nc_f32_to_bf16_rn(ev[i] * inv_e * nc_bf16_to_f32(norm_e[d]));
        dst_h[d] = nc_f32_to_bf16_rn(hv[i] * inv_h * nc_bf16_to_f32(norm_h[d]));
    }
}

// Batched RMSNorm(3072) F32 `[B, 3072]` -> BF16 `[B, 3072]` (`grid = B`, `block = 256`).
extern "C" __global__ void nc_rmsnorm_3072_f32_to_bf16_batch(
    const float* __restrict__ src_f32,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ dst_bf16,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* src = src_f32 + static_cast<size_t>(b) * kNcDim;
    float vals[12];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float v = src[i * 256 + tid];
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = nc_warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float inv = rsqrtf(nc_warp_sum(tot) * (1.0f / 3072.0f) + eps);
    uint16_t* dst = dst_bf16 + static_cast<size_t>(b) * kNcDim;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int d = i * 256 + tid;
        dst[d] = nc_f32_to_bf16_rn(vals[i] * inv * nc_bf16_to_f32(norm_w[d]));
    }
}

// ============================================================================
// 13. Stage 4B: Split-8 Zero-Barrier Parallel GDP r=3 Prefill (192 CTAs -> 100% of 80 SMs!)
//     1. `nc_gdp_prep_chunk`: in-place L2-normalizes q, k0, k1, k2 in `conv_out` AND
//        precomputes sigmoid(beta), exp(neg_exp_a * softplus(decay + dt_bias)) in `raw_in`!
//     2. `nc_gdp_householder3_recur_split8`: `grid = (24, 8) = 192 CTAs`, `block = 128` (4 warps x 2 rows),
//        prefetches 8 tokens per SMEM barrier (`32x` fewer barriers!) and writes `o_raw[B, 24, 64]`.
//     3. `nc_gdp_out_gate_rmsnorm_chunk`: `grid = (24, B)`, `block = 64`, applies SiLU(gate) + RMSNorm(64).
// ============================================================================

extern "C" __global__ void nc_gdp_prep_chunk(
    float* __restrict__ conv_out,       // [B, 16896] F32 (q, k0..k2 normalized IN-PLACE!)
    float* __restrict__ raw_in,         // [B, 18528] F32 (beta, decay transformed IN-PLACE!)
    const float* __restrict__ neg_exp_a,// [24] F32
    const float* __restrict__ dt_bias,  // [24] F32
    int B
) {
    const int h = blockIdx.x; // 0..23
    const int t = blockIdx.y; // 0..B-1
    if (h >= kNcGdpHeads || t >= B) return;
    const int warp = threadIdx.x >> 5; // 0..3 (warp 0=q, 1..3=k0..k2)
    const int lane = threadIdx.x & 31; // 0..31

    float* co = conv_out + static_cast<size_t>(t) * kNcGdpConvCh;
    float* vec = (warp == 0)
        ? (co + h * kNcGdpDk)
        : (co + 3072 + ((warp - 1) * kNcGdpHeads + h) * kNcGdpDk);
    const float v0 = vec[lane];
    const float v1 = vec[lane + 32];
    const float v2 = vec[lane + 64];
    const float v3 = vec[lane + 96];
    const float nsq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = rsqrtf(nsq + 1.0e-6f);
    vec[lane]      = v0 * inv;
    vec[lane + 32] = v1 * inv;
    vec[lane + 64] = v2 * inv;
    vec[lane + 96] = v3 * inv;

    if (warp == 0 && lane < 3) {
        float* beta_raw = raw_in + static_cast<size_t>(t) * 18528 + kNcGdpConvCh + kNcGdpVDim;
        const int idx = lane * kNcGdpHeads + h;
        beta_raw[idx] = 1.0f / (1.0f + nc_fast_exp(-beta_raw[idx]));
    } else if (warp == 1 && lane == 0) {
        float* decay_raw = raw_in + static_cast<size_t>(t) * 18528 + kNcGdpConvCh + kNcGdpVDim + kNcGdpHeads * kNcGdpR;
        const float sp = nc_fast_softplus(decay_raw[h] + dt_bias[h]);
        decay_raw[h] = nc_fast_exp(neg_exp_a[h] * sp);
    }
}

extern "C" __global__ void nc_gdp_householder3_recur_split8(
    const float* __restrict__ conv_out, // [B, 16896] F32 (pre-normalized q, k0..k2!)
    const float* __restrict__ raw_in,   // [B, 18528] F32 (pre-computed beta, decay!)
    float* __restrict__ state,          // [24, 64, 128] F32
    float* __restrict__ o_raw,          // [B, 1536] F32
    int B
) {
    const int h = blockIdx.x;  // 0..23
    const int sp = blockIdx.y; // 0..7 (each split owns 8 v_rows = 4 warps x 2 rows!)
    if (h >= kNcGdpHeads || sp >= 8) return;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int v_base_row = sp * 8 + warp * 2;

    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;
    float st0[2], st1[2], st2[2], st3[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float* S_row = S_head + (v_base_row + r) * kNcGdpDk;
        st0[r] = S_row[lane];
        st1[r] = S_row[lane + 32];
        st2[r] = S_row[lane + 64];
        st3[r] = S_row[lane + 96];
    }

    // Batch-prefetch 8 tokens of normalized q[128], k[3][128], beta[3], decay -> 1 barrier per 8 tokens!
    __shared__ float s_q[8][128];
    __shared__ float s_k[8][3][128];
    __shared__ float s_beta[8][3];
    __shared__ float s_dec[8];

    for (int t0 = 0; t0 < B; t0 += 8) {
        const int live = min(8, B - t0);
        for (int dt = 0; dt < live; ++dt) {
            const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh;
            s_q[dt][tid]    = co[h * kNcGdpDk + tid];
            s_k[dt][0][tid] = co[3072 + (0 * kNcGdpHeads + h) * kNcGdpDk + tid];
            s_k[dt][1][tid] = co[3072 + (1 * kNcGdpHeads + h) * kNcGdpDk + tid];
            s_k[dt][2][tid] = co[3072 + (2 * kNcGdpHeads + h) * kNcGdpDk + tid];
        }
        if (tid < live * 4) {
            const int dt = tid >> 2;
            const int f = tid & 3;
            const float* ri = raw_in + static_cast<size_t>(t0 + dt) * 18528 + kNcGdpConvCh + kNcGdpVDim;
            if (f < 3) {
                s_beta[dt][f] = ri[f * kNcGdpHeads + h];
            } else {
                s_dec[dt] = ri[kNcGdpHeads * kNcGdpR + h];
            }
        }
        __syncthreads();

        for (int dt = 0; dt < live; ++dt) {
            const float* v_tok = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + 9216;
            const float q0 = s_q[dt][lane], q1 = s_q[dt][lane + 32], q2 = s_q[dt][lane + 64], q3 = s_q[dt][lane + 96];
            const float k0_0 = s_k[dt][0][lane], k0_1 = s_k[dt][0][lane + 32], k0_2 = s_k[dt][0][lane + 64], k0_3 = s_k[dt][0][lane + 96];
            const float k1_0 = s_k[dt][1][lane], k1_1 = s_k[dt][1][lane + 32], k1_2 = s_k[dt][1][lane + 64], k1_3 = s_k[dt][1][lane + 96];
            const float k2_0 = s_k[dt][2][lane], k2_1 = s_k[dt][2][lane + 32], k2_2 = s_k[dt][2][lane + 64], k2_3 = s_k[dt][2][lane + 96];
            const float b0 = s_beta[dt][0], b1 = s_beta[dt][1], b2 = s_beta[dt][2];
            const float dec = s_dec[dt];

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int v_row = v_base_row + r;
                float s0 = st0[r] * dec;
                float s1 = st1[r] * dec;
                float s2 = st2[r] * dec;
                float s3 = st3[r] * dec;
                {
                    const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
                    const float d = b0 * (v_tok[(0 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                    s0 = fmaf(d, k0_0, s0); s1 = fmaf(d, k0_1, s1); s2 = fmaf(d, k0_2, s2); s3 = fmaf(d, k0_3, s3);
                }
                {
                    const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
                    const float d = b1 * (v_tok[(1 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                    s0 = fmaf(d, k1_0, s0); s1 = fmaf(d, k1_1, s1); s2 = fmaf(d, k1_2, s2); s3 = fmaf(d, k1_3, s3);
                }
                {
                    const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
                    const float d = b2 * (v_tok[(2 * kNcGdpHeads + h) * kNcGdpDv + v_row] - pred);
                    s0 = fmaf(d, k2_0, s0); s1 = fmaf(d, k2_1, s1); s2 = fmaf(d, k2_2, s2); s3 = fmaf(d, k2_3, s3);
                }
                st0[r] = s0; st1[r] = s1; st2[r] = s2; st3[r] = s3;
                const float o = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * kNcGdpQScale;
                if (lane == 0) {
                    o_raw[static_cast<size_t>(t0 + dt) * kNcGdpVDim + h * kNcGdpDv + v_row] = o;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float* S_row = S_head + (v_base_row + r) * kNcGdpDk;
        S_row[lane]      = st0[r];
        S_row[lane + 32] = st1[r];
        S_row[lane + 64] = st2[r];
        S_row[lane + 96] = st3[r];
    }
}

extern "C" __global__ void nc_gdp_out_gate_rmsnorm_chunk(
    const float* __restrict__ o_raw,      // [B, 1536] F32
    const float* __restrict__ raw_in,     // [B, 18528] F32 (gate @ 16896)
    const uint16_t* __restrict__ o_norm_w,// [1536] BF16
    uint16_t* __restrict__ out_bf16,      // [B, 1536] BF16
    float eps_rms,
    int B
) {
    const int h = blockIdx.x; // 0..23
    const int t = blockIdx.y; // 0..B-1
    if (h >= kNcGdpHeads || t >= B) return;
    const int tid = threadIdx.x; // 0..63
    const int warp = tid >> 5;   // 0..1
    const int lane = tid & 31;

    const int col = h * kNcGdpDv + tid;
    const float o = o_raw[static_cast<size_t>(t) * kNcGdpVDim + col];
    const float g = raw_in[static_cast<size_t>(t) * 18528 + kNcGdpConvCh + col];
    const float val = o * nc_silu(g);

    __shared__ float s_rms[2];
    const float sq = nc_warp_sum(val * val);
    if (lane == 0) s_rms[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_rms[0] + s_rms[1]) * (1.0f / 64.0f) + eps_rms);
    out_bf16[static_cast<size_t>(t) * kNcGdpVDim + col] =
        nc_f32_to_bf16_rn(val * inv * nc_bf16_to_f32(o_norm_w[col]));
}

// ============================================================================
// 14. Stage 4C: cuBLASLt NVFP4 Activation Quant/Epilogue & Chunked WY TF32 GDP r=3
// ============================================================================

// Quantize `[B, K]` BF16 -> linear `CUDA_R_4F_E2M1` `[B, K/2]` + Blackwell `128x4` swizzled
// `VEC16_UE4M3` block scales + per-token `out_gs[B]` F32 for `cuBLASLt` NVFP4 GEMM!
// Grid: `(1, ceil(B / 128) * 128, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) nc_quant_bf16_to_nvfp4_swizzle(
    const uint16_t* __restrict__ x_bf16, // [B, K] BF16 (K % 64 == 0)
    uint8_t* __restrict__ out_u8,        // [B, K/2] linear E2M1
    uint8_t* __restrict__ out_sc_swiz,   // [ceil(B/128)*128, K/16] swizzled UE4M3
    float* __restrict__ out_gs,          // [B] F32
    int K,
    int B
) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = K >> 4;
    const int num_k4 = (nblocks + 3) >> 2;
    if (row >= B) {
        for (int blk = tid; blk < num_k4 * 4; blk += 256) {
            out_sc_swiz[nc_swizzle_sc_off(row, blk, num_k4)] = 0u;
        }
        return;
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(row) * K);
    const int n_u4 = K >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        const uint4 p = src_u4[i];
        amax = fmaxf(amax, fmaxf(fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu))),
                                 fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.x >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu))),
                                 fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.y >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu))),
                                 fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.z >> 16)))));
        amax = fmaxf(amax, fmaxf(fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu))),
                                 fabsf(nc_bf16_to_f32(static_cast<uint16_t>(p.w >> 16)))));
    }
    amax = nc_warp_max(amax);
    __shared__ float sm_red[8];
    __shared__ float gs_s, inv_gs_s;
    if ((tid & 31) == 0) sm_red[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm_red[w]);
        const float gs = m * (1.0f / 2688.0f);
        out_gs[row] = gs;
        gs_s = gs;
        inv_gs_s = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    }
    __syncthreads();
    const float gs = gs_s;
    const float inv_gs = inv_gs_s;

    uint2* dst_u2 = reinterpret_cast<uint2*>(out_u8 + static_cast<size_t>(row) * (K >> 1));
    for (int blk = tid; blk < nblocks; blk += 256) {
        const uint4 p0 = src_u4[blk * 2];
        const uint4 p1 = src_u4[blk * 2 + 1];
        float v[16];
        v[0]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu));
        v[1]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.x >> 16));
        v[2]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu));
        v[3]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.y >> 16));
        v[4]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu));
        v[5]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.z >> 16));
        v[6]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu));
        v[7]  = nc_bf16_to_f32(static_cast<uint16_t>(p0.w >> 16));
        v[8]  = nc_bf16_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu));
        v[9]  = nc_bf16_to_f32(static_cast<uint16_t>(p1.x >> 16));
        v[10] = nc_bf16_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu));
        v[11] = nc_bf16_to_f32(static_cast<uint16_t>(p1.y >> 16));
        v[12] = nc_bf16_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu));
        v[13] = nc_bf16_to_f32(static_cast<uint16_t>(p1.z >> 16));
        v[14] = nc_bf16_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu));
        v[15] = nc_bf16_to_f32(static_cast<uint16_t>(p1.w >> 16));

        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bmax = fmaxf(bmax, fabsf(v[j]));
        const uint8_t sc_b = nc_f32_to_ue4m3_byte((bmax * (1.0f / 6.0f)) * inv_gs);
        out_sc_swiz[nc_swizzle_sc_off(row, blk, num_k4)] = sc_b;
        const float eff = nc_ue4m3_to_f32(sc_b) * gs;
        const float inv_e = (eff > 0.0f) ? (1.0f / eff) : 0.0f;

        uint32_t w0 = 0u, w1 = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint16_t c0, c1;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
                : "=h"(c0) : "f"(v[2 * j] * inv_e), "f"(v[2 * j + 1] * inv_e));
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }\n"
                : "=h"(c1) : "f"(v[8 + 2 * j] * inv_e), "f"(v[9 + 2 * j] * inv_e));
            w0 |= static_cast<uint32_t>(c0 & 0xFFu) << (8 * j);
            w1 |= static_cast<uint32_t>(c1 & 0xFFu) << (8 * j);
        }
#else
        auto q4 = [](float x) -> uint32_t {
            uint32_t s = (x < 0.0f) ? 8u : 0u;
            float a = fabsf(x);
            uint32_t mag = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                           (a < 1.75f) ? 3u : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u :
                           (a < 5.0f)  ? 6u : 7u;
            return s | mag;
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0 = q4(v[2 * j] * inv_e) | (q4(v[2 * j + 1] * inv_e) << 4);
            uint32_t b1 = q4(v[8 + 2 * j] * inv_e) | (q4(v[9 + 2 * j] * inv_e) << 4);
            w0 |= b0 << (8 * j);
            w1 |= b1 << (8 * j);
        }
#endif
        dst_u2[blk] = make_uint2(w0, w1);
    }
}

// Vectorized `float4` epilogue applying per-token `x_gs[b]` and per-row `w_scale2[m]` after
// `cuBLASLt` NVFP4 GEMM (`out_mode`: 0=in-place F32, 1=accum F32, 2=BF16, 3=clamped_relu2_16 BF16).
// Grid: `(ceil((B * M / 4) / 256), 1, 1)`, Block: `256` (`M % 4 == 0`).
extern "C" __global__ void nc_nvfp4_epilogue_scale(
    const float* __restrict__ src_f32,   // [B, M] F32 (may alias dst when out_mode == 0)
    void* __restrict__ dst_raw,          // [B, M] F32 or BF16
    const float* __restrict__ w_scale2,  // [M] F32
    const float* __restrict__ x_gs,      // [B] F32
    int M,
    int B,
    int out_mode
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m4 = M >> 2;
    const size_t total4 = static_cast<size_t>(B) * m4;
    if (idx4 >= total4) return;
    const int b = static_cast<int>(idx4 / m4);
    const int c4 = static_cast<int>(idx4 - static_cast<size_t>(b) * m4);

    const float xg = x_gs[b];
    const float4 ws = reinterpret_cast<const float4*>(w_scale2)[c4];
    const float4 raw = reinterpret_cast<const float4*>(src_f32)[idx4];
    const float v0 = raw.x * (ws.x * xg);
    const float v1 = raw.y * (ws.y * xg);
    const float v2 = raw.z * (ws.z * xg);
    const float v3 = raw.w * (ws.w * xg);

    if (out_mode == 0) {
        reinterpret_cast<float4*>(dst_raw)[idx4] = make_float4(v0, v1, v2, v3);
    } else if (out_mode == 1) {
        float4 cur = reinterpret_cast<const float4*>(dst_raw)[idx4];
        reinterpret_cast<float4*>(dst_raw)[idx4] = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
    } else if (out_mode == 2) {
        uint32_t lo = static_cast<uint32_t>(nc_f32_to_bf16_rn(v0)) | (static_cast<uint32_t>(nc_f32_to_bf16_rn(v1)) << 16);
        uint32_t hi = static_cast<uint32_t>(nc_f32_to_bf16_rn(v2)) | (static_cast<uint32_t>(nc_f32_to_bf16_rn(v3)) << 16);
        reinterpret_cast<uint2*>(dst_raw)[idx4] = make_uint2(lo, hi);
    } else {
        uint32_t lo = static_cast<uint32_t>(nc_f32_to_bf16_rn(nc_clamped_relu2_16(v0)))
                    | (static_cast<uint32_t>(nc_f32_to_bf16_rn(nc_clamped_relu2_16(v1))) << 16);
        uint32_t hi = static_cast<uint32_t>(nc_f32_to_bf16_rn(nc_clamped_relu2_16(v2)))
                    | (static_cast<uint32_t>(nc_f32_to_bf16_rn(nc_clamped_relu2_16(v3))) << 16);
        reinterpret_cast<uint2*>(dst_raw)[idx4] = make_uint2(lo, hi);
    }
}

// Hardware TF32 Tensor Core `m16n8k8` helper (`10`-bit mantissa + full FP32 exponent -> zero overflow!).
__device__ __forceinline__ uint32_t nc_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void nc_mma_tf32_m16n8k8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Stage 4C / Issue `#1679` Chunked WY TF32 GDP r=3 Kernel 1 (`C = 16` tokens -> `M = 48` rank-1 Householder steps).
// Proven in `NemoChonkMacroWy1679.lean`: `27,840 B <= 31,744 B` user SMEM (`2 CTAs/SM`, full `64 KiB` L1 cache),
// `Block = 256` (`8` warps -> `16 warps/SM`, `4.0x` prior occupancy), `12` balanced lower-triangular tiles,
// Warp-0 lockstep `__syncwarp` for `m = 1..32` (`94 -> 31` CTA barriers), `K[:, 64..127]` Step 4->5 reuse, `0-ULP` exact!
extern "C" __global__ __launch_bounds__(256, 2) void nc_gdp_wy_prep_c16(
    const float* __restrict__ conv_out, // [B, 16896] F32 (normalized q, k0..k2, raw v0..v2)
    const float* __restrict__ raw_in,   // [B, 18528] F32 (pre-computed beta, decay)
    float* __restrict__ wy_ws,          // >= n_chunks * 24 * (48*128 + 48*64 + 16*48 + 16) floats
    int B
) {
    const int h = blockIdx.x; // 0..23
    const int c = blockIdx.y; // 0..n_chunks-1
    const int n_chunks = (B + 15) >> 4;
    if (h >= kNcGdpHeads || c >= n_chunks) return;

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int tl = lane & 3;     // 0..3
    const int t0 = c * 16;
    const int live_t = min(16, B - t0);

    const size_t total_ch = static_cast<size_t>(n_chunks) * kNcGdpHeads;
    const size_t ch_idx = static_cast<size_t>(c) * kNcGdpHeads + h;
    float* W_out = wy_ws + ch_idx * (48 * 128);
    float* U_out = wy_ws + total_ch * (48 * 128) + ch_idx * (48 * 64);
    float* T_out = wy_ws + total_ch * (48 * 128 + 48 * 64) + ch_idx * (16 * 48);
    float* G_out = wy_ws + total_ch * (48 * 128 + 48 * 64 + 16 * 48) + ch_idx * 16;

    __shared__ __align__(16) float s_k[48][leansonic::verified::kNcGdpWyHalfStride1679]; // 13,056 B
    __shared__ __align__(16) float s_q[16][leansonic::verified::kNcGdpWyHalfStride1679]; //  4,352 B
    __shared__ __align__(16) float s_a[48][leansonic::verified::kNcGdpWyAStride1679];    //  9,984 B
    __shared__ float s_beta[48];                                                         //    192 B
    __shared__ float s_scale_m[48];                                                      //    192 B
    __shared__ float s_g[16];                                                            //     64 B

    // 1. Zero `s_a`, load `beta[48]`, cumulative log-decay `g[16]`, and Half-0 `K[:, 0..63]` (`float4`)
    for (int idx = tid; idx < 48 * leansonic::verified::kNcGdpWyAStride1679; idx += leansonic::verified::kNcGdpWyBlockThreads1679) {
        (&s_a[0][0])[idx] = 0.0f;
    }
    if (tid < 48) {
        const int dt = tid / 3;
        const int j = tid - dt * 3;
        if (dt < live_t) {
            const float* ri = raw_in + static_cast<size_t>(t0 + dt) * kNcGdpInRows + kNcGdpConvCh + kNcGdpVDim;
            s_beta[tid] = ri[j * kNcGdpHeads + h];
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int dt = 0; dt < 16; ++dt) {
            if (dt < live_t) {
                const float dec = raw_in[static_cast<size_t>(t0 + dt) * kNcGdpInRows + kNcGdpConvCh + kNcGdpVDim + kNcGdpHeads * kNcGdpR + h];
                acc_g += __logf(fmaxf(dec, 1.0e-30f));
            }
            s_g[dt] = acc_g;
            G_out[dt] = acc_g;
        }
    }
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const int dt = m / 3;
        const int j = m - dt * 3;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < live_t) {
            const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk;
            v4 = reinterpret_cast<const float4*>(co)[c4];
        }
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
    }
    __syncthreads();

    if (tid < 48) {
        s_scale_m[tid] = s_beta[tid] * __expf(s_g[tid / 3]);
    }

    // 2. Compute strictly lower-triangular L = diag(beta) * exp(g[m/3]-g[p/3]) * (K @ K^T) -> s_a[48][52]
    //    12 active lower-triangular `(mt, nt)` tiles packed 5 bits/tile (`(mt << 3) | nt`, 0 local memory!).
    static constexpr uint64_t kLowerTilePack = leansonic::verified::kNcGdpWyLowerTilePack1679;

    float l0_0 = 0.0f, l0_1 = 0.0f, l0_2 = 0.0f, l0_3 = 0.0f;
    float l1_0 = 0.0f, l1_1 = 0.0f, l1_2 = 0.0f, l1_3 = 0.0f;
    {
        const uint32_t code0 = static_cast<uint32_t>((kLowerTilePack >> (warp * 5)) & 0x1FULL);
        const int m_base0 = static_cast<int>(code0 >> 3) * 16;
        const int n_base0 = static_cast<int>(code0 & 7u) * 8;
        #pragma unroll
        for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
            const uint32_t a0 = nc_f32_to_tf32(s_k[m_base0 + g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_k[m_base0 + g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_k[m_base0 + g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_k[m_base0 + g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[n_base0 + g][kk + tl]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[n_base0 + g][kk + tl + 4]);
            nc_mma_tf32_m16n8k8(l0_0, l0_1, l0_2, l0_3, a0, a1, a2, a3, b0, b1);
        }
        if (warp < 4) {
            const uint32_t code1 = static_cast<uint32_t>((kLowerTilePack >> ((warp + 8) * 5)) & 0x1FULL);
            const int m_base1 = static_cast<int>(code1 >> 3) * 16;
            const int n_base1 = static_cast<int>(code1 & 7u) * 8;
            #pragma unroll
            for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_k[m_base1 + g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_k[m_base1 + g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_k[m_base1 + g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_k[m_base1 + g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_k[n_base1 + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_k[n_base1 + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(l1_0, l1_1, l1_2, l1_3, a0, a1, a2, a3, b0, b1);
            }
        }
    }
    __syncthreads();

    // Load Half-1 `K[:, 64..127]` (`float4`) & finish `K @ K^T` (`0-ULP` ascending `kk = 0..120`!)
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const int dt = m / 3;
        const int j = m - dt * 3;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < live_t) {
            const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk + 64;
            v4 = reinterpret_cast<const float4*>(co)[c4];
        }
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
    }
    __syncthreads();

    {
        const uint32_t code0 = static_cast<uint32_t>((kLowerTilePack >> (warp * 5)) & 0x1FULL);
        const int m_base0 = static_cast<int>(code0 >> 3) * 16;
        const int n_base0 = static_cast<int>(code0 & 7u) * 8;
        #pragma unroll
        for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
            const uint32_t a0 = nc_f32_to_tf32(s_k[m_base0 + g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_k[m_base0 + g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_k[m_base0 + g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_k[m_base0 + g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[n_base0 + g][kk + tl]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[n_base0 + g][kk + tl + 4]);
            nc_mma_tf32_m16n8k8(l0_0, l0_1, l0_2, l0_3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base0 + g;
        const int r1 = r0 + 8;
        const int p0 = n_base0 + 2 * tl;
        const int p1 = p0 + 1;
        s_a[r0][p0] = (p0 < r0) ? (s_beta[r0] * __expf(s_g[r0 / 3] - s_g[p0 / 3]) * l0_0) : ((p0 == r0) ? 1.0f : 0.0f);
        s_a[r0][p1] = (p1 < r0) ? (s_beta[r0] * __expf(s_g[r0 / 3] - s_g[p1 / 3]) * l0_1) : ((p1 == r0) ? 1.0f : 0.0f);
        s_a[r1][p0] = (p0 < r1) ? (s_beta[r1] * __expf(s_g[r1 / 3] - s_g[p0 / 3]) * l0_2) : ((p0 == r1) ? 1.0f : 0.0f);
        s_a[r1][p1] = (p1 < r1) ? (s_beta[r1] * __expf(s_g[r1 / 3] - s_g[p1 / 3]) * l0_3) : ((p1 == r1) ? 1.0f : 0.0f);

        if (warp < 4) {
            const uint32_t code1 = static_cast<uint32_t>((kLowerTilePack >> ((warp + 8) * 5)) & 0x1FULL);
            const int m_base1 = static_cast<int>(code1 >> 3) * 16;
            const int n_base1 = static_cast<int>(code1 & 7u) * 8;
            #pragma unroll
            for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_k[m_base1 + g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_k[m_base1 + g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_k[m_base1 + g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_k[m_base1 + g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_k[n_base1 + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_k[n_base1 + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(l1_0, l1_1, l1_2, l1_3, a0, a1, a2, a3, b0, b1);
            }
            const int r0b = m_base1 + g;
            const int r1b = r0b + 8;
            const int p0b = n_base1 + 2 * tl;
            const int p1b = p0b + 1;
            s_a[r0b][p0b] = (p0b < r0b) ? (s_beta[r0b] * __expf(s_g[r0b / 3] - s_g[p0b / 3]) * l1_0) : ((p0b == r0b) ? 1.0f : 0.0f);
            s_a[r0b][p1b] = (p1b < r0b) ? (s_beta[r0b] * __expf(s_g[r0b / 3] - s_g[p1b / 3]) * l1_1) : ((p1b == r0b) ? 1.0f : 0.0f);
            s_a[r1b][p0b] = (p0b < r1b) ? (s_beta[r1b] * __expf(s_g[r1b / 3] - s_g[p0b / 3]) * l1_2) : ((p0b == r1b) ? 1.0f : 0.0f);
            s_a[r1b][p1b] = (p1b < r1b) ? (s_beta[r1b] * __expf(s_g[r1b / 3] - s_g[p1b / 3]) * l1_3) : ((p1b == r1b) ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    // 3. Invert unit lower-triangular `(I + L)^-1` in `s_a[48][52]` (`0-ULP` exact!):
    //    Rows `m = 1..32` run inside Warp 0 (`__syncwarp`), rows `m = 33..47` synchronize ONLY
    //    Warps 0..1 (`bar.sync 1, 64`), while Warps 2..7 (`192` threads) concurrently preload
    //    Half-0 `K[:, 0..63]` & `Q[:, 0..63]` for Step 4 (`94 -> 1` full-CTA barrier!)
    if (tid < leansonic::verified::kNcGdpWyBarSyncThreads1679) {
        if (warp == 0) {
            for (int m = 1; m <= leansonic::verified::kNcGdpWyWarp0InvRows1679; ++m) {
                float val = 0.0f;
                if (lane < m) {
                    float sum = s_a[m][lane];
                    for (int q = lane + 1; q < m; ++q) {
                        sum = fmaf(s_a[m][q], s_a[q][lane], sum);
                    }
                    val = -sum;
                }
                __syncwarp(0xFFFFFFFFu);
                if (lane < m) s_a[m][lane] = val;
                __syncwarp(0xFFFFFFFFu);
            }
        }
        asm volatile("bar.sync 1, 64;" ::: "memory");
        for (int m = leansonic::verified::kNcGdpWyWarp0InvRows1679 + 1; m < 48; ++m) {
            float val = 0.0f;
            if (tid < m) {
                float sum = s_a[m][tid];
                for (int q = tid + 1; q < m; ++q) {
                    sum = fmaf(s_a[m][q], s_a[q][tid], sum);
                }
                val = -sum;
            }
            asm volatile("bar.sync 1, 64;" ::: "memory");
            if (tid < m) s_a[m][tid] = val;
            asm volatile("bar.sync 1, 64;" ::: "memory");
        }
    } else {
        const int th = tid - leansonic::verified::kNcGdpWyBarSyncThreads1679;
        for (int idx4 = th;
             idx4 < 48 * 16;
             idx4 += (leansonic::verified::kNcGdpWyBlockThreads1679 - leansonic::verified::kNcGdpWyBarSyncThreads1679)) {
            const int m = idx4 >> 4;
            const int c4 = idx4 & 15;
            const int dt = m / 3;
            const int j = m - dt * 3;
            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dt < live_t) {
                const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk;
                v4 = reinterpret_cast<const float4*>(co)[c4];
            }
            reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
        }
        for (int idx4 = th;
             idx4 < 16 * 16;
             idx4 += (leansonic::verified::kNcGdpWyBlockThreads1679 - leansonic::verified::kNcGdpWyBarSyncThreads1679)) {
            const int dt_q = idx4 >> 4;
            const int c4_q = idx4 & 15;
            float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dt_q < live_t) {
                const float* co = conv_out + static_cast<size_t>(t0 + dt_q) * kNcGdpConvCh + h * kNcGdpDk;
                q4 = reinterpret_cast<const float4*>(co)[c4_q];
            }
            reinterpret_cast<float4*>(&s_q[dt_q][0])[c4_q] = q4;
        }
    }
    __syncthreads();

    // 4. Compute causal decayed `T_out[16, 48] = exp(g[t] - g[p/3]) * (Q @ K^T)` (`6` tiles across warps `0..5`!)
    float t0_c = 0.0f, t1_c = 0.0f, t2_c = 0.0f, t3_c = 0.0f;
    if (warp < 6) {
        const int n_base = warp * 8;
        #pragma unroll
        for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
            const uint32_t a0 = nc_f32_to_tf32(s_q[g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_q[g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_q[g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_q[g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[n_base + g][kk + tl]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[n_base + g][kk + tl + 4]);
            nc_mma_tf32_m16n8k8(t0_c, t1_c, t2_c, t3_c, a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    // Load Half-1 `K[:, 64..127]` (reused immediately in Step 5a!) & Half-1 `Q[:, 64..127]`
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const int dt = m / 3;
        const int j = m - dt * 3;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < live_t) {
            const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk + 64;
            v4 = reinterpret_cast<const float4*>(co)[c4];
        }
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
    }
    {
        const int dt_q = tid >> 4;
        const int c4_q = tid & 15;
        float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt_q < live_t) {
            const float* co = conv_out + static_cast<size_t>(t0 + dt_q) * kNcGdpConvCh + h * kNcGdpDk + 64;
            q4 = reinterpret_cast<const float4*>(co)[c4_q];
        }
        reinterpret_cast<float4*>(&s_q[dt_q][0])[c4_q] = q4;
    }
    __syncthreads();

    if (warp < 6) {
        const int n_base = warp * 8;
        #pragma unroll
        for (int kk = 0; kk < leansonic::verified::kNcGdpWyHalfDk1679; kk += 8) {
            const uint32_t a0 = nc_f32_to_tf32(s_q[g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_q[g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_q[g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_q[g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[n_base + g][kk + tl]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[n_base + g][kk + tl + 4]);
            nc_mma_tf32_m16n8k8(t0_c, t1_c, t2_c, t3_c, a0, a1, a2, a3, b0, b1);
        }
        const int t_r0 = g;
        const int t_r1 = g + 8;
        const int p0 = n_base + 2 * tl;
        const int p1 = p0 + 1;
        T_out[t_r0 * 48 + p0] = (p0 < 3 * (t_r0 + 1)) ? (__expf(s_g[t_r0] - s_g[p0 / 3]) * t0_c) : 0.0f;
        T_out[t_r0 * 48 + p1] = (p1 < 3 * (t_r0 + 1)) ? (__expf(s_g[t_r0] - s_g[p1 / 3]) * t1_c) : 0.0f;
        T_out[t_r1 * 48 + p0] = (p0 < 3 * (t_r1 + 1)) ? (__expf(s_g[t_r1] - s_g[p0 / 3]) * t2_c) : 0.0f;
        T_out[t_r1 * 48 + p1] = (p1 < 3 * (t_r1 + 1)) ? (__expf(s_g[t_r1] - s_g[p1 / 3]) * t3_c) : 0.0f;
    }
    __syncthreads();

    // 5a. Scale resident Half-1 `K[:, 64..127]` in-place by `s_scale_m[m]` (`0` reload!) -> `W_out[:, 64..127]` (`3` tiles/warp)
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const float sc = s_scale_m[m];
        float4 v4 = reinterpret_cast<const float4*>(&s_k[m][0])[c4];
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = make_float4(v4.x * sc, v4.y * sc, v4.z * sc, v4.w * sc);
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int tile = warp + it * 8; // 0..23
        const int mt = tile >> 3;       // 0..2
        const int nt = tile & 7;        // 0..7
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 8) {
            if (kk >= m_base + 16) break;
            const uint32_t a0 = nc_f32_to_tf32(s_a[m_base + g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_a[m_base + g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[kk + tl][n_base + g]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[kk + tl + 4][n_base + g]);
            nc_mma_tf32_m16n8k8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base + g;
        const int r1 = r0 + 8;
        const int col = 64 + n_base + 2 * tl;
        W_out[r0 * 128 + col]     = c0;
        W_out[r0 * 128 + col + 1] = c1;
        W_out[r1 * 128 + col]     = c2;
        W_out[r1 * 128 + col + 1] = c3;
    }
    __syncthreads();

    // 5b. Fused load + scale Half-0 `K[:, 0..63]` -> `W_out[:, 0..63]` (`3` tiles/warp)
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const int dt = m / 3;
        const int j = m - dt * 3;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < live_t) {
            const float sc = s_scale_m[m];
            const float* co = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk;
            const float4 raw4 = reinterpret_cast<const float4*>(co)[c4];
            v4 = make_float4(raw4.x * sc, raw4.y * sc, raw4.z * sc, raw4.w * sc);
        }
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int tile = warp + it * 8; // 0..23
        const int mt = tile >> 3;       // 0..2
        const int nt = tile & 7;        // 0..7
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 8) {
            if (kk >= m_base + 16) break;
            const uint32_t a0 = nc_f32_to_tf32(s_a[m_base + g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_a[m_base + g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[kk + tl][n_base + g]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[kk + tl + 4][n_base + g]);
            nc_mma_tf32_m16n8k8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base + g;
        const int r1 = r0 + 8;
        const int col = n_base + 2 * tl;
        W_out[r0 * 128 + col]     = c0;
        W_out[r0 * 128 + col + 1] = c1;
        W_out[r1 * 128 + col]     = c2;
        W_out[r1 * 128 + col + 1] = c3;
    }
    __syncthreads();

    // 6. Reuse `s_k[48][68]` for `V_scaled[m, d] = beta[m] * V[m, d]` -> `U_out[48, 64] = A @ V_scaled` (`3` tiles/warp)!
    for (int idx4 = tid; idx4 < 48 * 16; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int m = idx4 >> 4;
        const int c4 = idx4 & 15;
        const int dt = m / 3;
        const int j = m - dt * 3;
        float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dt < live_t) {
            const float bm = s_beta[m];
            const float* v_tok = conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + 9216 + (j * kNcGdpHeads + h) * kNcGdpDv;
            const float4 raw4 = reinterpret_cast<const float4*>(v_tok)[c4];
            v4 = make_float4(raw4.x * bm, raw4.y * bm, raw4.z * bm, raw4.w * bm);
        }
        reinterpret_cast<float4*>(&s_k[m][0])[c4] = v4;
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int tile = warp + it * 8; // 0..23
        const int mt = tile >> 3;       // 0..2
        const int nt = tile & 7;        // 0..7
        const int m_base = mt * 16;
        const int n_base = nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 8) {
            if (kk >= m_base + 16) break;
            const uint32_t a0 = nc_f32_to_tf32(s_a[m_base + g][kk + tl]);
            const uint32_t a1 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl]);
            const uint32_t a2 = nc_f32_to_tf32(s_a[m_base + g][kk + tl + 4]);
            const uint32_t a3 = nc_f32_to_tf32(s_a[m_base + g + 8][kk + tl + 4]);
            const uint32_t b0 = nc_f32_to_tf32(s_k[kk + tl][n_base + g]);
            const uint32_t b1 = nc_f32_to_tf32(s_k[kk + tl + 4][n_base + g]);
            nc_mma_tf32_m16n8k8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = m_base + g;
        const int r1 = r0 + 8;
        const int col = n_base + 2 * tl;
        U_out[r0 * 64 + col]     = c0;
        U_out[r0 * 64 + col + 1] = c1;
        U_out[r1 * 64 + col]     = c2;
        U_out[r1 * 64 + col + 1] = c3;
    }
}

// Stage 4C / Issue `#1679` Chunked WY TF32 GDP r=3 Kernel 2: Inter-Chunk State Scan.
// Proven in `NemoChonkMacroWy1679.lean`: `31,744 B <= 31,744 B` user SMEM (`32 KiB` exact with `1,024 B`
// driver-reserved -> `2 CTAs/SM`, full `64 KiB` L1 cache), collapsing all `24 x 4 = 96` CTAs from `2` waves
// (`80 + 16`) into `1` single wave across all `sm >= 48` Blackwell GPUs, hiding all global loads behind TF32 MMAs
// via Warps 4..7 register prefetch + conflict-free odd-stride `s_ut/s_tqk[16][49]` (`2.02x` faster, `0-ULP` exact!).
extern "C" __global__ __launch_bounds__(256, 2) void nc_gdp_wy_scan_c16(
    const float* __restrict__ conv_out, // [B, 16896] F32
    const float* __restrict__ wy_ws,    // W_out, U_out, T_out, G_out from `nc_gdp_wy_prep_c16`
    float* __restrict__ state,          // [24, 64, 128] F32 (updated in-place!)
    float* __restrict__ o_raw,          // [B, 1536] F32
    int B
) {
    const int h = blockIdx.x;  // 0..23
    const int sp = blockIdx.y; // 0..3 (`16` v-rows per split!)
    const int n_chunks = (B + 15) >> 4;
    if (h >= kNcGdpHeads || sp >= leansonic::verified::kNcGdpWyScanSplits1679 || n_chunks <= 0) return;

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int tl = lane & 3;     // 0..3
    const int v_base = sp * 16;
    const size_t total_ch = static_cast<size_t>(n_chunks) * kNcGdpHeads;

    const float* W_base = wy_ws;
    const float* U_base = wy_ws + total_ch * (48 * 128);
    const float* T_base = wy_ws + total_ch * (48 * 128 + 48 * 64);
    const float* G_base = wy_ws + total_ch * (48 * 128 + 48 * 64 + 16 * 48);

    __shared__ __align__(16) float s_s[16][leansonic::verified::kNcGdpWyFullStride1679];     //  8,448 B
    __shared__ __align__(16) float s_wk[leansonic::verified::kNcGdpWyScanWkRows1679][leansonic::verified::kNcGdpWyFullStride1679]; // 16,896 B
    __shared__ __align__(16) float s_ut[16][leansonic::verified::kNcGdpWyScanOddStride1679]; //  3,136 B
    __shared__ __align__(16) float s_tqk[16][leansonic::verified::kNcGdpWyScanOddStride1679];//  3,136 B
    __shared__ float s_exp_g[16];                                                            //     64 B
    __shared__ float s_exp_end[16];                                                          //     64 B

    // Prologue: load initial recurrent state `S[v_base..v_base+15, 0..127]` AND chunk 0's `G_0`, `W_0[0..31]`, `T_0`
    // in the same initial barrier!
    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;
    for (int idx4 = tid; idx4 < 16 * 32; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int v = idx4 >> 5;
        const int c4 = idx4 & 31;
        reinterpret_cast<float4*>(&s_s[v][0])[c4] =
            reinterpret_cast<const float4*>(S_head + (v_base + v) * kNcGdpDk)[c4];
    }
    {
        const size_t ch0 = static_cast<size_t>(h);
        const float* W0 = W_base + ch0 * (48 * 128);
        const float* T0 = T_base + ch0 * (16 * 48);
        const float* G0 = G_base + ch0 * 16;
        if (tid < 16) {
            const float g_dt = G0[tid];
            const float g_last = G0[15];
            s_exp_g[tid] = __expf(g_dt);
            s_exp_end[tid] = __expf(g_last - g_dt);
        }
        for (int idx4 = tid; idx4 < 32 * 32; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
            const int m = idx4 >> 5;
            const int c4 = idx4 & 31;
            reinterpret_cast<float4*>(&s_wk[m][0])[c4] =
                reinterpret_cast<const float4*>(W0 + m * 128)[c4];
        }
        for (int idx = tid; idx < 16 * 48; idx += leansonic::verified::kNcGdpWyBlockThreads1679) {
            const int tr = idx / 48;
            const int tc = idx - tr * 48;
            s_tqk[tr][tc] = T0[idx];
        }
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * 16;
        const int live_t = min(16, B - t0);
        const size_t ch_idx = static_cast<size_t>(c) * kNcGdpHeads + h;
        const float* W_ch = W_base + ch_idx * (48 * 128);
        const float* U_ch = U_base + ch_idx * (48 * 64);

        // Stage 1: Warps 0..3 compute `U_true^T[:, 0..31]` while Warps 4..7 prefetch `Q_scaled` & `W_ch[32..47]`!
        float4 pf_q0, pf_q1, pf_q2, pf_q3;
        float4 pf_w0, pf_w1, pf_w2, pf_w3;
        if (warp < 4) {
            const int n_base = warp * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_s[g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_s[g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_s[g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_s[g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_wk[n_base + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_wk[n_base + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int v0 = g;
            const int v1 = g + 8;
            const int m0 = n_base + 2 * tl;
            const int m1 = m0 + 1;
            s_ut[v0][m0] = U_ch[m0 * 64 + v_base + v0] - c0;
            s_ut[v0][m1] = U_ch[m1 * 64 + v_base + v0] - c1;
            s_ut[v1][m0] = U_ch[m0 * 64 + v_base + v1] - c2;
            s_ut[v1][m1] = U_ch[m1 * 64 + v_base + v1] - c3;
        } else {
            const int th = tid - 128;
            const int c4 = th & 31;
            const int r_base = th >> 5;
            auto load_q = [&](int row) -> float4 {
                if (row >= live_t) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float eg = s_exp_g[row];
                const float4 rq = reinterpret_cast<const float4*>(conv_out + static_cast<size_t>(t0 + row) * kNcGdpConvCh + h * kNcGdpDk)[c4];
                return make_float4(rq.x * eg, rq.y * eg, rq.z * eg, rq.w * eg);
            };
            pf_q0 = load_q(r_base);
            pf_q1 = load_q(r_base + 4);
            pf_q2 = load_q(r_base + 8);
            pf_q3 = load_q(r_base + 12);
            pf_w0 = reinterpret_cast<const float4*>(W_ch + (32 + r_base) * 128)[c4];
            pf_w1 = reinterpret_cast<const float4*>(W_ch + (36 + r_base) * 128)[c4];
            pf_w2 = reinterpret_cast<const float4*>(W_ch + (40 + r_base) * 128)[c4];
            pf_w3 = reinterpret_cast<const float4*>(W_ch + (44 + r_base) * 128)[c4];
        }
        __syncthreads();

        // Stage 2: Warps 4..7 commit prefetched `Q_scaled` & `W_ch[32..47]` from registers (`0` DRAM stall!)
        if (warp >= 4) {
            const int th = tid - 128;
            const int c4 = th & 31;
            const int r_base = th >> 5;
            reinterpret_cast<float4*>(&s_wk[r_base][0])[c4]      = pf_q0;
            reinterpret_cast<float4*>(&s_wk[r_base + 4][0])[c4]  = pf_q1;
            reinterpret_cast<float4*>(&s_wk[r_base + 8][0])[c4]  = pf_q2;
            reinterpret_cast<float4*>(&s_wk[r_base + 12][0])[c4] = pf_q3;
            reinterpret_cast<float4*>(&s_wk[16 + r_base][0])[c4] = pf_w0;
            reinterpret_cast<float4*>(&s_wk[20 + r_base][0])[c4] = pf_w1;
            reinterpret_cast<float4*>(&s_wk[24 + r_base][0])[c4] = pf_w2;
            reinterpret_cast<float4*>(&s_wk[28 + r_base][0])[c4] = pf_w3;
        }
        __syncthreads();

        // Stage 3: Warps 0..1 compute `Q_scaled @ S^T + T_qk[:, 0..31] @ U_true[0..31, :]`,
        //          Warps 2..3 compute `U_true^T[:, 32..47]`,
        //          Warps 4..7 prefetch `K[0..31][128]` into registers!
        float o_c0 = 0.0f, o_c1 = 0.0f, o_c2 = 0.0f, o_c3 = 0.0f;
        if (warp < 2) {
            const int n_base = warp * 8;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_wk[g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_wk[g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_wk[g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_wk[g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_s[n_base + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_s[n_base + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(o_c0, o_c1, o_c2, o_c3, a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_tqk[g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_tqk[g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_tqk[g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_tqk[g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_ut[n_base + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_ut[n_base + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(o_c0, o_c1, o_c2, o_c3, a0, a1, a2, a3, b0, b1);
            }
        } else if (warp < 4) {
            const int wk_off = 16 + (warp - 2) * 8;
            const int n_base = 32 + (warp - 2) * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_s[g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_s[g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_s[g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_s[g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_wk[wk_off + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_wk[wk_off + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int v0 = g;
            const int v1 = g + 8;
            const int m0 = n_base + 2 * tl;
            const int m1 = m0 + 1;
            s_ut[v0][m0] = U_ch[m0 * 64 + v_base + v0] - c0;
            s_ut[v0][m1] = U_ch[m1 * 64 + v_base + v0] - c1;
            s_ut[v1][m0] = U_ch[m0 * 64 + v_base + v1] - c2;
            s_ut[v1][m1] = U_ch[m1 * 64 + v_base + v1] - c3;
        } else {
            const int th = tid - 128;
            const int c4 = th & 31;
            const int r_base = th >> 5;
            auto load_k = [&](int m) -> float4 {
                const int dt = m / 3;
                const int j = m - dt * 3;
                if (dt >= live_t) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                return reinterpret_cast<const float4*>(conv_out + static_cast<size_t>(t0 + dt) * kNcGdpConvCh + 3072 + (j * kNcGdpHeads + h) * kNcGdpDk)[c4];
            };
            pf_q0 = load_k(r_base);
            pf_q1 = load_k(r_base + 4);
            pf_q2 = load_k(r_base + 8);
            pf_q3 = load_k(r_base + 12);
            pf_w0 = load_k(r_base + 16);
            pf_w1 = load_k(r_base + 20);
            pf_w2 = load_k(r_base + 24);
            pf_w3 = load_k(r_base + 28);
        }
        __syncthreads();

        // Stage 4: Warps 0..1 finish `kk = 32, 40` of `T_qk @ U_true` & write `o_raw`,
        //          while Warps 4..7 commit `K[0..31][128]` into `s_wk[0..31]` (`0` hazard!)
        if (warp < 2) {
            const int n_base = warp * 8;
            #pragma unroll
            for (int kk = 32; kk < 48; kk += 8) {
                const uint32_t a0 = nc_f32_to_tf32(s_tqk[g][kk + tl]);
                const uint32_t a1 = nc_f32_to_tf32(s_tqk[g + 8][kk + tl]);
                const uint32_t a2 = nc_f32_to_tf32(s_tqk[g][kk + tl + 4]);
                const uint32_t a3 = nc_f32_to_tf32(s_tqk[g + 8][kk + tl + 4]);
                const uint32_t b0 = nc_f32_to_tf32(s_ut[n_base + g][kk + tl]);
                const uint32_t b1 = nc_f32_to_tf32(s_ut[n_base + g][kk + tl + 4]);
                nc_mma_tf32_m16n8k8(o_c0, o_c1, o_c2, o_c3, a0, a1, a2, a3, b0, b1);
            }
            const int tr0 = g;
            const int tr1 = g + 8;
            const int vc0 = v_base + n_base + 2 * tl;
            if (tr0 < live_t) {
                o_raw[static_cast<size_t>(t0 + tr0) * kNcGdpVDim + h * kNcGdpDv + vc0]     = o_c0 * kNcGdpQScale;
                o_raw[static_cast<size_t>(t0 + tr0) * kNcGdpVDim + h * kNcGdpDv + vc0 + 1] = o_c1 * kNcGdpQScale;
            }
            if (tr1 < live_t) {
                o_raw[static_cast<size_t>(t0 + tr1) * kNcGdpVDim + h * kNcGdpDv + vc0]     = o_c2 * kNcGdpQScale;
                o_raw[static_cast<size_t>(t0 + tr1) * kNcGdpVDim + h * kNcGdpDv + vc0 + 1] = o_c3 * kNcGdpQScale;
            }
        } else if (warp >= 4) {
            const int th = tid - 128;
            const int c4 = th & 31;
            const int r_base = th >> 5;
            reinterpret_cast<float4*>(&s_wk[r_base][0])[c4]      = pf_q0;
            reinterpret_cast<float4*>(&s_wk[r_base + 4][0])[c4]  = pf_q1;
            reinterpret_cast<float4*>(&s_wk[r_base + 8][0])[c4]  = pf_q2;
            reinterpret_cast<float4*>(&s_wk[r_base + 12][0])[c4] = pf_q3;
            reinterpret_cast<float4*>(&s_wk[16 + r_base][0])[c4] = pf_w0;
            reinterpret_cast<float4*>(&s_wk[20 + r_base][0])[c4] = pf_w1;
            reinterpret_cast<float4*>(&s_wk[24 + r_base][0])[c4] = pf_w2;
            reinterpret_cast<float4*>(&s_wk[28 + r_base][0])[c4] = pf_w3;
        }
        __syncthreads();

        // Stage 5: Prefetch `K[32..47][128]` (`2` float4s/thread) while all 8 warps compute `kk = 0..24` of `S` update
        //          with on-the-fly `s_exp_end` scaling (`0-ULP` identical to SMEM pre-scaling, `-1` barrier!)
        float4 pf_kt0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 pf_kt1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {
            const int c4 = tid & 31;
            const int mr0 = tid >> 5;
            const int mr1 = mr0 + 8;
            const int m0 = 32 + mr0, dt0 = m0 / 3, j0 = m0 - dt0 * 3;
            const int m1 = 32 + mr1, dt1 = m1 / 3, j1 = m1 - dt1 * 3;
            if (dt0 < live_t) pf_kt0 = reinterpret_cast<const float4*>(conv_out + static_cast<size_t>(t0 + dt0) * kNcGdpConvCh + 3072 + (j0 * kNcGdpHeads + h) * kNcGdpDk)[c4];
            if (dt1 < live_t) pf_kt1 = reinterpret_cast<const float4*>(conv_out + static_cast<size_t>(t0 + dt1) * kNcGdpConvCh + 3072 + (j1 * kNcGdpHeads + h) * kNcGdpDk)[c4];
        }

        const float dec_end = s_exp_g[15];
        const int nb0 = (warp * 2) * 8;
        const int nb1 = nb0 + 8;
        const int col0 = nb0 + 2 * tl;
        const int col1 = nb1 + 2 * tl;
        float s0_0 = s_s[g][col0] * dec_end;
        float s0_1 = s_s[g][col0 + 1] * dec_end;
        float s0_2 = s_s[g + 8][col0] * dec_end;
        float s0_3 = s_s[g + 8][col0 + 1] * dec_end;
        float s1_0 = s_s[g][col1] * dec_end;
        float s1_1 = s_s[g][col1 + 1] * dec_end;
        float s1_2 = s_s[g + 8][col1] * dec_end;
        float s1_3 = s_s[g + 8][col1 + 1] * dec_end;

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const float e0 = s_exp_end[(kk + tl) / 3];
            const float e1 = s_exp_end[(kk + tl + 4) / 3];
            const uint32_t a0 = nc_f32_to_tf32(s_ut[g][kk + tl] * e0);
            const uint32_t a1 = nc_f32_to_tf32(s_ut[g + 8][kk + tl] * e0);
            const uint32_t a2 = nc_f32_to_tf32(s_ut[g][kk + tl + 4] * e1);
            const uint32_t a3 = nc_f32_to_tf32(s_ut[g + 8][kk + tl + 4] * e1);
            const uint32_t b00 = nc_f32_to_tf32(s_wk[kk + tl][nb0 + g]);
            const uint32_t b01 = nc_f32_to_tf32(s_wk[kk + tl + 4][nb0 + g]);
            const uint32_t b10 = nc_f32_to_tf32(s_wk[kk + tl][nb1 + g]);
            const uint32_t b11 = nc_f32_to_tf32(s_wk[kk + tl + 4][nb1 + g]);
            nc_mma_tf32_m16n8k8(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);
            nc_mma_tf32_m16n8k8(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();

        // Stage 6: Commit `K[32..47]` -> `s_wk[0..15]`; if `c + 1 < n_chunks`, also stage `W_{c+1}[16..31]` & `T_{c+1}`!
        {
            const int c4 = tid & 31;
            const int mr0 = tid >> 5;
            reinterpret_cast<float4*>(&s_wk[mr0][0])[c4]     = pf_kt0;
            reinterpret_cast<float4*>(&s_wk[mr0 + 8][0])[c4] = pf_kt1;
            if (c + 1 < n_chunks) {
                const size_t ch_next = static_cast<size_t>(c + 1) * kNcGdpHeads + h;
                const float* W_next = W_base + ch_next * (48 * 128);
                const float* T_next = T_base + ch_next * (16 * 48);
                reinterpret_cast<float4*>(&s_wk[16 + mr0][0])[c4] = reinterpret_cast<const float4*>(W_next + (16 + mr0) * 128)[c4];
                reinterpret_cast<float4*>(&s_wk[24 + mr0][0])[c4] = reinterpret_cast<const float4*>(W_next + (24 + mr0) * 128)[c4];
                for (int idx = tid; idx < 16 * 48; idx += leansonic::verified::kNcGdpWyBlockThreads1679) {
                    const int tr = idx / 48;
                    const int tc = idx - tr * 48;
                    s_tqk[tr][tc] = T_next[idx];
                }
            }
        }
        __syncthreads();

        // Stage 7: Prefetch `W_{c+1}[0..15]` into registers while finishing `kk = 32, 40` of `S` update!
        float4 pf_wn0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 pf_wn1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (c + 1 < n_chunks) {
            const size_t ch_next = static_cast<size_t>(c + 1) * kNcGdpHeads + h;
            const float* W_next = W_base + ch_next * (48 * 128);
            const int c4 = tid & 31;
            const int mr0 = tid >> 5;
            pf_wn0 = reinterpret_cast<const float4*>(W_next + mr0 * 128)[c4];
            pf_wn1 = reinterpret_cast<const float4*>(W_next + (mr0 + 8) * 128)[c4];
        }

        #pragma unroll
        for (int kk = 32; kk < 48; kk += 8) {
            const int kr = kk - 32;
            const float e0 = s_exp_end[(kk + tl) / 3];
            const float e1 = s_exp_end[(kk + tl + 4) / 3];
            const uint32_t a0 = nc_f32_to_tf32(s_ut[g][kk + tl] * e0);
            const uint32_t a1 = nc_f32_to_tf32(s_ut[g + 8][kk + tl] * e0);
            const uint32_t a2 = nc_f32_to_tf32(s_ut[g][kk + tl + 4] * e1);
            const uint32_t a3 = nc_f32_to_tf32(s_ut[g + 8][kk + tl + 4] * e1);
            const uint32_t b00 = nc_f32_to_tf32(s_wk[kr + tl][nb0 + g]);
            const uint32_t b01 = nc_f32_to_tf32(s_wk[kr + tl + 4][nb0 + g]);
            const uint32_t b10 = nc_f32_to_tf32(s_wk[kr + tl][nb1 + g]);
            const uint32_t b11 = nc_f32_to_tf32(s_wk[kr + tl + 4][nb1 + g]);
            nc_mma_tf32_m16n8k8(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);
            nc_mma_tf32_m16n8k8(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
        }
        s_s[g][col0]         = s0_0;
        s_s[g][col0 + 1]     = s0_1;
        s_s[g + 8][col0]     = s0_2;
        s_s[g + 8][col0 + 1] = s0_3;
        s_s[g][col1]         = s1_0;
        s_s[g][col1 + 1]     = s1_1;
        s_s[g + 8][col1]     = s1_2;
        s_s[g + 8][col1 + 1] = s1_3;

        if (c + 1 < n_chunks) {
            __syncthreads();
            const size_t ch_next = static_cast<size_t>(c + 1) * kNcGdpHeads + h;
            const float* G_next = G_base + ch_next * 16;
            if (tid < 16) {
                const float g_dt = G_next[tid];
                const float g_last = G_next[15];
                s_exp_g[tid] = __expf(g_dt);
                s_exp_end[tid] = __expf(g_last - g_dt);
            }
            const int c4 = tid & 31;
            const int mr0 = tid >> 5;
            reinterpret_cast<float4*>(&s_wk[mr0][0])[c4]     = pf_wn0;
            reinterpret_cast<float4*>(&s_wk[mr0 + 8][0])[c4] = pf_wn1;
        }
        __syncthreads();
    }

    // Store updated recurrent state `S[v_base..v_base+15, 0..127]` (`float4`)
    for (int idx4 = tid; idx4 < 16 * 32; idx4 += leansonic::verified::kNcGdpWyBlockThreads1679) {
        const int v = idx4 >> 5;
        const int c4 = idx4 & 31;
        reinterpret_cast<float4*>(S_head + (v_base + v) * kNcGdpDk)[c4] =
            reinterpret_cast<const float4*>(&s_s[v][0])[c4];
    }
}

// ============================================================================
// 16. Issue `#1680`: Multi-Slot (`C = 2..16`) `0-ULP` Batched Decode Kernels
//     - Per-slot flat pointer-table GDP Conv1d + 3x Householder + DSA KV Store + Split-KV MQA
//     - `16 KiB` (`3 CTAs/SM`) conflict-free SMEM `nc_nvfp4_gemv_b16_1680` (`16×` weight share)
//     - `8 KiB` (`4 CTAs/SM`) conflict-free SMEM `nc_bf16_gemv_b16_1680` (`16×` weight share)
//     - `MAX_GROUP_K = 3` (`24 KiB <= 31,744 B` -> `2 CTAs/SM`) `nc_moe_*_dedup_b16_1680`
// ============================================================================

static __device__ __forceinline__ uint8_t nc_load_u8_via_u32_1680(
    const uint8_t* __restrict__ base,
    size_t byte_off
) {
    const uint32_t w = __ldcs(&reinterpret_cast<const uint32_t*>(base)[byte_off >> 2]);
    return static_cast<uint8_t>((w >> ((byte_off & 3u) << 3)) & 0xFFu);
}

// Hoistable E2M1x16 -> 8 x half2 unpack (`0-ULP` identical to `nc_dot16_e2m1_h2_f32`, avoids 16x/3x opaque asm duplication!).
__device__ __forceinline__ void nc_unpack_e2m1x16_h2_1680(uint2 wv, uint4& h0, uint4& h1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h0.x), "=r"(h0.y), "=r"(h0.z), "=r"(h0.w) : "r"(wv.x));
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(h1.x), "=r"(h1.y), "=r"(h1.z), "=r"(h1.w) : "r"(wv.y));
#else
    h0.x = nc_e2m1x2_to_f16x2(wv.x);
    h0.y = nc_e2m1x2_to_f16x2(wv.x >> 8);
    h0.z = nc_e2m1x2_to_f16x2(wv.x >> 16);
    h0.w = nc_e2m1x2_to_f16x2(wv.x >> 24);
    h1.x = nc_e2m1x2_to_f16x2(wv.y);
    h1.y = nc_e2m1x2_to_f16x2(wv.y >> 8);
    h1.z = nc_e2m1x2_to_f16x2(wv.y >> 16);
    h1.w = nc_e2m1x2_to_f16x2(wv.y >> 24);
#endif
}

__device__ __forceinline__ float nc_dot16_unpacked_h2_f32_1680(
    const uint4& h0,
    const uint4& h1,
    const uint4& x0,
    const uint4& x1
) {
    uint32_t acc = 0u;
    acc = nc_hfma2_u32(h0.x, x0.x, acc);
    acc = nc_hfma2_u32(h0.y, x0.y, acc);
    acc = nc_hfma2_u32(h0.z, x0.z, acc);
    acc = nc_hfma2_u32(h0.w, x0.w, acc);
    acc = nc_hfma2_u32(h1.x, x1.x, acc);
    acc = nc_hfma2_u32(h1.y, x1.y, acc);
    acc = nc_hfma2_u32(h1.z, x1.z, acc);
    acc = nc_hfma2_u32(h1.w, x1.w, acc);
    return nc_h2_sum_f32(acc);
}

// 16.1 Device-driven multi-slot token embedding (`CUDA Graph` compatible, `0-ULP` == `nc_embed_wide_init_batch`).
extern "C" __global__ void nc_embed_wide_init_multislot_1680(
    const uint16_t* __restrict__ tok_embd, // [vocab, 3072] BF16
    const int* __restrict__ d_tok_ids,     // [B] I32 in step_ctrl_dev
    float* __restrict__ streams,           // [B, 3, 3072] F32
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kNcDim) return;
    const int raw_i = d_tok_ids[b];
    const uint64_t tid = (raw_i >= 0 && raw_i < kNcVocab)
        ? static_cast<uint64_t>(raw_i)
        : 0ull;
    const float v = nc_bf16_to_f32(tok_embd[tid * kNcDim + d]);
    const int base = b * 3 * kNcDim + d;
    streams[base]              = v;
    streams[base + kNcDim]     = v;
    streams[base + 2 * kNcDim] = v;
}

// 16.2 Per-slot GDP causal conv1d (k = 4) + SiLU (`grid = (66, B)`, `block = 256`, `0-ULP` == `nc_gdp_conv_silu_step`).
extern "C" __global__ void nc_gdp_conv_silu_multislot_1680(
    const float* __restrict__ raw_in,            // [B, 18528] F32
    const uint16_t* __restrict__ conv_w,         // [16896, 4] BF16
    float* const* __restrict__ conv_state_ptrs,  // [max_slots * 32] -> [16896, 3] F32
    const int* __restrict__ slot_ids,            // [B] I32
    float* __restrict__ conv_out,                // [B, 16896] F32
    int gdp_idx,
    int B
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= kNcGdpConvCh) return;
    const int slot = slot_ids[b];
    float* conv_state = conv_state_ptrs[slot * leansonic::verified::kNcGdpLayers1680 + gdp_idx];
    float* st = conv_state + c * 3;
    const uint16_t* cw = conv_w + c * 4;
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float cur = raw_in[static_cast<size_t>(b) * kNcGdpInRows + c];

    float y = nc_bf16_to_f32(cw[0]) * s0;
    y = fmaf(nc_bf16_to_f32(cw[1]), s1, y);
    y = fmaf(nc_bf16_to_f32(cw[2]), s2, y);
    y = fmaf(nc_bf16_to_f32(cw[3]), cur, y);

    st[0] = s1;
    st[1] = s2;
    st[2] = cur;
    conv_out[static_cast<size_t>(b) * kNcGdpConvCh + c] = nc_silu(y);
}

// 16.3 Per-slot 3x Householder GDP recurrence (`grid = (24, B)`, `block = 512`, `0-ULP` == `nc_gdp_householder3_step`).
extern "C" __global__ void __launch_bounds__(512, 2) nc_gdp_householder3_multislot_1680(
    const float* __restrict__ conv_out_all,      // [B, 16896] F32
    const float* __restrict__ raw_in_all,        // [B, 18528] F32
    const float* __restrict__ neg_exp_a,         // [24] F32
    const float* __restrict__ dt_bias,           // [24] F32
    const uint16_t* __restrict__ o_norm_w,       // [1536] BF16
    float* const* __restrict__ gdp_state_ptrs,   // [max_slots * 32] -> [24, 64, 128] F32
    const int* __restrict__ slot_ids,            // [B] I32
    uint16_t* __restrict__ out_bf16_all,         // [B, 1536] BF16
    float eps_rms,
    int gdp_idx,
    int B
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= kNcGdpHeads || b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int slot = slot_ids[b];
    const float* conv_out = conv_out_all + static_cast<size_t>(b) * kNcGdpConvCh;
    const float* raw_in = raw_in_all + static_cast<size_t>(b) * kNcGdpInRows;
    const float* gate_raw = raw_in + kNcGdpConvCh;
    const float* beta_raw = gate_raw + kNcGdpVDim;
    const float* decay_raw = beta_raw + kNcGdpHeads * kNcGdpR;
    float* state = gdp_state_ptrs[slot * leansonic::verified::kNcGdpLayers1680 + gdp_idx];
    uint16_t* out_bf16 = out_bf16_all + static_cast<size_t>(b) * kNcGdpVDim;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_out[64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;
    __shared__ float s_rms[2];

    if (warp < 4) {
        const float* src = (warp == 0)
            ? (conv_out + h * kNcGdpDk)
            : (conv_out + 3072 + ((warp - 1) * kNcGdpHeads + h) * kNcGdpDk);
        const float v0 = src[lane];
        const float v1 = src[lane + 32];
        const float v2 = src[lane + 64];
        const float v3 = src[lane + 96];
        const float nsq = nc_warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = rsqrtf(nsq + 1.0e-6f);
        float* dst = (warp == 0) ? s_q : s_k[warp - 1];
        dst[lane]      = v0 * inv;
        dst[lane + 32] = v1 * inv;
        dst[lane + 64] = v2 * inv;
        dst[lane + 96] = v3 * inv;
    } else if (warp == 4 && lane < 3) {
        s_beta[lane] = 1.0f / (1.0f + nc_fast_exp(-beta_raw[lane * kNcGdpHeads + h]));
    } else if (warp == 5 && lane == 0) {
        const float x = decay_raw[h] + dt_bias[h];
        const float sp = nc_fast_softplus(x);
        s_decay = nc_fast_exp(neg_exp_a[h] * sp);
    }
    __syncthreads();

    const float q0 = s_q[lane],      q1 = s_q[lane + 32],      q2 = s_q[lane + 64],      q3 = s_q[lane + 96];
    const float k0_0 = s_k[0][lane], k0_1 = s_k[0][lane + 32], k0_2 = s_k[0][lane + 64], k0_3 = s_k[0][lane + 96];
    const float k1_0 = s_k[1][lane], k1_1 = s_k[1][lane + 32], k1_2 = s_k[1][lane + 64], k1_3 = s_k[1][lane + 96];
    const float k2_0 = s_k[2][lane], k2_1 = s_k[2][lane + 32], k2_2 = s_k[2][lane + 64], k2_3 = s_k[2][lane + 96];
    const float beta0 = s_beta[0], beta1 = s_beta[1], beta2 = s_beta[2];
    const float dec = s_decay;

    const float* v_base = conv_out + 3072 + 9216;
    float* S_head = state + static_cast<size_t>(h) * kNcGdpDv * kNcGdpDk;

    #pragma unroll
    for (int r_local = 0; r_local < 4; ++r_local) {
        const int v_row = warp * 4 + r_local;
        float* S_row = S_head + v_row * kNcGdpDk;

        float s0 = S_row[lane]      * dec;
        float s1 = S_row[lane + 32] * dec;
        float s2 = S_row[lane + 64] * dec;
        float s3 = S_row[lane + 96] * dec;

        {
            const float pred = nc_warp_sum(s0 * k0_0 + s1 * k0_1 + s2 * k0_2 + s3 * k0_3);
            const float v0 = v_base[(0 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta0 * (v0 - pred);
            s0 = fmaf(d, k0_0, s0);
            s1 = fmaf(d, k0_1, s1);
            s2 = fmaf(d, k0_2, s2);
            s3 = fmaf(d, k0_3, s3);
        }
        {
            const float pred = nc_warp_sum(s0 * k1_0 + s1 * k1_1 + s2 * k1_2 + s3 * k1_3);
            const float v1 = v_base[(1 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta1 * (v1 - pred);
            s0 = fmaf(d, k1_0, s0);
            s1 = fmaf(d, k1_1, s1);
            s2 = fmaf(d, k1_2, s2);
            s3 = fmaf(d, k1_3, s3);
        }
        {
            const float pred = nc_warp_sum(s0 * k2_0 + s1 * k2_1 + s2 * k2_2 + s3 * k2_3);
            const float v2 = v_base[(2 * kNcGdpHeads + h) * kNcGdpDv + v_row];
            const float d = beta2 * (v2 - pred);
            s0 = fmaf(d, k2_0, s0);
            s1 = fmaf(d, k2_1, s1);
            s2 = fmaf(d, k2_2, s2);
            s3 = fmaf(d, k2_3, s3);
        }

        S_row[lane]      = s0;
        S_row[lane + 32] = s1;
        S_row[lane + 64] = s2;
        S_row[lane + 96] = s3;

        const float o = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3) * kNcGdpQScale;
        if (lane == 0) {
            const float g = gate_raw[h * kNcGdpDv + v_row];
            s_out[v_row] = o * nc_silu(g);
        }
    }
    __syncthreads();

    float val = 0.0f;
    if (tid < 64) {
        val = s_out[tid];
        const float sq_w = nc_warp_sum(val * val);
        if (lane == 0) s_rms[warp] = sq_w;
    }
    __syncthreads();
    if (tid < 64) {
        const float inv = rsqrtf((s_rms[0] + s_rms[1]) * (1.0f / 64.0f) + eps_rms);
        const int idx = h * kNcGdpDv + tid;
        out_bf16[idx] = nc_f32_to_bf16_rn(val * inv * nc_bf16_to_f32(o_norm_w[idx]));
    }
}

// 16.4 Per-slot INT8 DSA KV + LayerNorm'd Indexer K Store (`grid = B`, `block = 256`, `0-ULP`).
extern "C" __global__ void nc_dsa_kv_and_idx_k_store_multislot_int8_1680(
    const float* __restrict__ qkv_raw,           // [B, 4608] F32
    const float* __restrict__ idx_k_raw,         // [B, 128] F32
    const uint16_t* __restrict__ kn_w,           // [128] BF16
    const uint16_t* __restrict__ kn_b,           // [128] BF16
    int8_t* const* __restrict__ k_cache_ptrs,    // [max_slots * 8]
    float* const* __restrict__ k_scale_ptrs,     // [max_slots * 8]
    int8_t* const* __restrict__ v_cache_ptrs,    // [max_slots * 8]
    float* const* __restrict__ v_scale_ptrs,     // [max_slots * 8]
    int8_t* const* __restrict__ idx_k_ptrs,      // [max_slots * 8]
    float* const* __restrict__ idx_k_scale_ptrs, // [max_slots * 8]
    const int* __restrict__ slot_ids,            // [B] I32
    const int* __restrict__ slot_pos,            // [B] I32
    int dsa_idx,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int slot = slot_ids[b];
    const int pos = slot_pos[b];
    const int flat = slot * leansonic::verified::kNcDsaLayers1680 + dsa_idx;
    int8_t* k_cache_i8 = k_cache_ptrs[flat];
    float* k_scale = k_scale_ptrs[flat];
    int8_t* v_cache_i8 = v_cache_ptrs[flat];
    float* v_scale = v_scale_ptrs[flat];
    int8_t* idx_k_i8 = idx_k_ptrs[flat];
    float* idx_k_scale = idx_k_scale_ptrs[flat];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qkv = qkv_raw + static_cast<size_t>(b) * 4608;
    const float* ikr = idx_k_raw + static_cast<size_t>(b) * 128;

    const float kv = qkv[4096 + tid];
    const float vv = qkv[4096 + 256 + tid];
    const float kmax = nc_warp_max(fabsf(kv));
    const float vmax = nc_warp_max(fabsf(vv));

    __shared__ float s_km[8], s_vm[8], s_sum[4], s_sq[4], s_im[4];
    if (lane == 0) {
        s_km[warp] = kmax;
        s_vm[warp] = vmax;
    }
    const float ikv = (tid < 128) ? ikr[tid] : 0.0f;
    if (tid < 128) {
        const float wsum = nc_warp_sum(ikv);
        if (lane == 0) s_sum[warp] = wsum;
    }
    __syncthreads();

    float tk = (lane < 8) ? s_km[lane] : 0.0f;
    float tv = (lane < 8) ? s_vm[lane] : 0.0f;
    tk = nc_warp_max(tk);
    tv = nc_warp_max(tv);
    const float k_sc = (tk > 0.0f) ? (tk * (1.0f / 127.0f)) : 1.0f;
    const float v_sc = (tv > 0.0f) ? (tv * (1.0f / 127.0f)) : 1.0f;
    const float k_inv = (tk > 0.0f) ? (127.0f / tk) : 0.0f;
    const float v_inv = (tv > 0.0f) ? (127.0f / tv) : 0.0f;

    int ki = __float2int_rn(kv * k_inv);
    int vi = __float2int_rn(vv * v_inv);
    ki = max(-127, min(127, ki));
    vi = max(-127, min(127, vi));
    k_cache_i8[static_cast<size_t>(pos) * 256 + tid] = static_cast<int8_t>(ki);
    v_cache_i8[static_cast<size_t>(pos) * 256 + tid] = static_cast<int8_t>(vi);
    if (tid == 0) {
        k_scale[pos] = k_sc;
        v_scale[pos] = v_sc;
    }

    float diff = 0.0f;
    if (tid < 128) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        diff = ikv - mean;
        const float wsq = nc_warp_sum(diff * diff);
        if (lane == 0) s_sq[warp] = wsq;
    }
    __syncthreads();
    float ik_norm = 0.0f;
    if (tid < 128) {
        const float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float inv = rsqrtf(var + 1.0e-6f);
        ik_norm = diff * inv * nc_bf16_to_f32(kn_w[tid]) + nc_bf16_to_f32(kn_b[tid]);
        const float im = nc_warp_max(fabsf(ik_norm));
        if (lane == 0) s_im[warp] = im;
    }
    __syncthreads();
    if (tid < 128) {
        const float ti = fmaxf(fmaxf(s_im[0], s_im[1]), fmaxf(s_im[2], s_im[3]));
        const float i_sc = (ti > 0.0f) ? (ti * (1.0f / 127.0f)) : 1.0f;
        const float i_inv = (ti > 0.0f) ? (127.0f / ti) : 0.0f;
        int ii = __float2int_rn(ik_norm * i_inv);
        ii = max(-127, min(127, ii));
        idx_k_i8[static_cast<size_t>(pos) * 128 + tid] = static_cast<int8_t>(ii);
        if (tid == 0) idx_k_scale[pos] = i_sc;
    }
}

// 16.5 Per-slot BF16 DSA KV + LayerNorm'd Indexer K Store (`grid = B`, `block = 256`, `0-ULP`).
extern "C" __global__ void nc_dsa_kv_and_idx_k_store_multislot_bf16_1680(
    const float* __restrict__ qkv_raw,            // [B, 4608] F32
    const float* __restrict__ idx_k_raw,          // [B, 128] F32
    const uint16_t* __restrict__ kn_w,            // [128] BF16
    const uint16_t* __restrict__ kn_b,            // [128] BF16
    uint16_t* const* __restrict__ k_cache_ptrs,   // [max_slots * 8]
    uint16_t* const* __restrict__ v_cache_ptrs,   // [max_slots * 8]
    uint16_t* const* __restrict__ idx_k_ptrs,     // [max_slots * 8]
    const int* __restrict__ slot_ids,             // [B] I32
    const int* __restrict__ slot_pos,             // [B] I32
    int dsa_idx,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int slot = slot_ids[b];
    const int pos = slot_pos[b];
    const int flat = slot * leansonic::verified::kNcDsaLayers1680 + dsa_idx;
    uint16_t* k_cache = k_cache_ptrs[flat];
    uint16_t* v_cache = v_cache_ptrs[flat];
    uint16_t* idx_k_cache = idx_k_ptrs[flat];

    const int tid = threadIdx.x;
    const float* qkv = qkv_raw + static_cast<size_t>(b) * 4608;
    const float* ikr = idx_k_raw + static_cast<size_t>(b) * 128;
    k_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv[4096 + tid]);
    v_cache[static_cast<size_t>(pos) * 256 + tid] = nc_f32_to_bf16_rn(qkv[4096 + 256 + tid]);

    __shared__ float s_sum[4], s_sq[4];
    const float v = (tid < 128) ? ikr[tid] : 0.0f;
    if (tid < 128) {
        const float wsum = nc_warp_sum(v);
        if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    }
    __syncthreads();
    float diff = 0.0f;
    if (tid < 128) {
        const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
        diff = v - mean;
        const float wsq = nc_warp_sum(diff * diff);
        if ((tid & 31) == 0) s_sq[tid >> 5] = wsq;
    }
    __syncthreads();
    if (tid < 128) {
        const float var = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f);
        const float inv = rsqrtf(var + 1.0e-6f);
        const float out = diff * inv * nc_bf16_to_f32(kn_w[tid]) + nc_bf16_to_f32(kn_b[tid]);
        idx_k_cache[static_cast<size_t>(pos) * 128 + tid] = nc_f32_to_bf16_rn(out);
    }
}

// 16.6 Per-slot Split-KV INT8 MQA Decode (`u4` prefetch, `grid = (16, n_splits, B)`, `block = 256`, `0-ULP`).
// Pairs directly with `nc_dsa_mqa_split_merge_batch`. Supports mixed `seq_len <= 2048` and `seq_len > 2048`!
extern "C" __global__ void nc_dsa_mqa_decode_split_int8_u4_multislot_1680(
    const float* __restrict__ qkv_raw,          // [B, 4608] F32
    const int8_t* const* __restrict__ k_ptrs,   // [max_slots * 8]
    const float* const* __restrict__ ks_ptrs,   // [max_slots * 8]
    const int8_t* const* __restrict__ v_ptrs,   // [max_slots * 8]
    const float* const* __restrict__ vs_ptrs,   // [max_slots * 8]
    const int* __restrict__ slot_ids,           // [B] I32
    const int* __restrict__ slot_pos,           // [B] I32 (0-based current pos; seq_len = pos + 1)
    const int* __restrict__ topk_idx_all,       // nullable; if non-null `[B, 2048]` I32 for rows with seq_len > 2048
    float* __restrict__ split_o,                // [B, n_splits, 16, 256] F32
    float* __restrict__ split_ml,               // [B, n_splits, 16, 2] F32
    int dsa_idx,
    int n_splits,
    int B
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= kNcDsaHeads || sp >= n_splits || t >= B) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int slot = slot_ids[t];
    const int seq_len = slot_pos[t] + 1;
    const int flat = slot * leansonic::verified::kNcDsaLayers1680 + dsa_idx;
    const int8_t* k_cache = k_ptrs[flat];
    const float* k_scale = ks_ptrs[flat];
    const int8_t* v_cache = v_ptrs[flat];
    const float* v_scale = vs_ptrs[flat];
    const bool use_topk = (topk_idx_all != nullptr && seq_len > kNcDsaTopK);
    const int* row_topk = use_topk ? (topk_idx_all + static_cast<size_t>(t) * kNcDsaTopK) : nullptr;
    const int n_attend = use_topk ? kNcDsaTopK : seq_len;

    const float* qh = qkv_raw + static_cast<size_t>(t) * 4608 + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int idx = t_start + warp;
    for (; idx + 24 < t_end; idx += 32) {
        const int pos0 = (row_topk != nullptr) ? row_topk[idx]      : idx;
        const int pos1 = (row_topk != nullptr) ? row_topk[idx + 8]  : (idx + 8);
        const int pos2 = (row_topk != nullptr) ? row_topk[idx + 16] : (idx + 16);
        const int pos3 = (row_topk != nullptr) ? row_topk[idx + 24] : (idx + 24);

        const uint2 kv0 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint2 vv0 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos0) * 256)[lane];
        const float ks0 = k_scale[pos0];
        const float vs0 = v_scale[pos0];

        const uint2 kv1 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint2 vv1 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos1) * 256)[lane];
        const float ks1 = k_scale[pos1];
        const float vs1 = v_scale[pos1];

        const uint2 kv2 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint2 vv2 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos2) * 256)[lane];
        const float ks2 = k_scale[pos2];
        const float vs2 = v_scale[pos2];

        const uint2 kv3 = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos3) * 256)[lane];
        const uint2 vv3 = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos3) * 256)[lane];
        const float ks3 = k_scale[pos3];
        const float vs3 = v_scale[pos3];

        nc_dsa_mqa_int8_accum_step(qv, kv0, vv0, ks0, vs0, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv1, vv1, ks1, vs1, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv2, vv2, ks2, vs2, m_w, l_w, acc);
        nc_dsa_mqa_int8_accum_step(qv, kv3, vv3, ks3, vs3, m_w, l_w, acc);
    }
    for (; idx < t_end; idx += 8) {
        const int pos = (row_topk != nullptr) ? row_topk[idx] : idx;
        const uint2 kv = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint2 vv = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        const float ks = k_scale[pos];
        const float vs = v_scale[pos];
        nc_dsa_mqa_int8_accum_step(qv, kv, vv, ks, vs, m_w, l_w, acc);
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    const size_t sp_head = (static_cast<size_t>(t) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp))
        * static_cast<size_t>(kNcDsaHeads) + static_cast<size_t>(h);
    split_o[sp_head * 256 + d] = o_tot;
    if (d == 0) {
        split_ml[sp_head * 2 + 0] = m_tot;
        split_ml[sp_head * 2 + 1] = l_tot;
    }
}

// 16.7 Per-slot Split-KV BF16 MQA Decode (`u4` prefetch, `grid = (16, n_splits, B)`, `block = 256`, `0-ULP`).
extern "C" __global__ void nc_dsa_mqa_decode_split_bf16_u4_multislot_1680(
    const float* __restrict__ qkv_raw,           // [B, 4608] F32
    const uint16_t* const* __restrict__ k_ptrs,  // [max_slots * 8]
    const uint16_t* const* __restrict__ v_ptrs,  // [max_slots * 8]
    const int* __restrict__ slot_ids,            // [B] I32
    const int* __restrict__ slot_pos,            // [B] I32
    const int* __restrict__ topk_idx_all,        // nullable `[B, 2048]` I32
    float* __restrict__ split_o,                 // [B, n_splits, 16, 256] F32
    float* __restrict__ split_ml,                // [B, n_splits, 16, 2] F32
    int dsa_idx,
    int n_splits,
    int B
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    if (h >= kNcDsaHeads || sp >= n_splits || t >= B) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int slot = slot_ids[t];
    const int seq_len = slot_pos[t] + 1;
    const int flat = slot * leansonic::verified::kNcDsaLayers1680 + dsa_idx;
    const uint16_t* k_cache = k_ptrs[flat];
    const uint16_t* v_cache = v_ptrs[flat];
    const bool use_topk = (topk_idx_all != nullptr && seq_len > kNcDsaTopK);
    const int* row_topk = use_topk ? (topk_idx_all + static_cast<size_t>(t) * kNcDsaTopK) : nullptr;
    const int n_attend = use_topk ? kNcDsaTopK : seq_len;

    const float* qh = qkv_raw + static_cast<size_t>(t) * 4608 + h * 256 + lane * 8;
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qh[j] * kNcDsaAttnScale;

    const int chunk = (n_attend + n_splits - 1) / n_splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < n_attend) ? (t_start + chunk) : n_attend;

    float m_w = -1.0e30f;
    float l_w = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int idx = t_start + warp;
    for (; idx + 24 < t_end; idx += 32) {
        const int pos0 = (row_topk != nullptr) ? row_topk[idx]      : idx;
        const int pos1 = (row_topk != nullptr) ? row_topk[idx + 8]  : (idx + 8);
        const int pos2 = (row_topk != nullptr) ? row_topk[idx + 16] : (idx + 16);
        const int pos3 = (row_topk != nullptr) ? row_topk[idx + 24] : (idx + 24);

        const uint4 kv0 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint4 vv0 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos0) * 256)[lane];
        const uint4 kv1 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint4 vv1 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos1) * 256)[lane];
        const uint4 kv2 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint4 vv2 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos2) * 256)[lane];
        const uint4 kv3 = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos3) * 256)[lane];
        const uint4 vv3 = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos3) * 256)[lane];

        nc_dsa_mqa_bf16_accum_step(qv, kv0, vv0, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv1, vv1, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv2, vv2, m_w, l_w, acc);
        nc_dsa_mqa_bf16_accum_step(qv, kv3, vv3, m_w, l_w, acc);
    }
    for (; idx < t_end; idx += 8) {
        const int pos = (row_topk != nullptr) ? row_topk[idx] : idx;
        const uint4 kv = reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(pos) * 256)[lane];
        const uint4 vv = reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(pos) * 256)[lane];
        nc_dsa_mqa_bf16_accum_step(qv, kv, vv, m_w, l_w, acc);
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_o[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = nc_fast_exp(sm_m[w] - m_tot);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][d] * sc;
        }
    }
    const size_t sp_head = (static_cast<size_t>(t) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp))
        * static_cast<size_t>(kNcDsaHeads) + static_cast<size_t>(h);
    split_o[sp_head * 256 + d] = o_tot;
    if (d == 0) {
        split_ml[sp_head * 2 + 0] = m_tot;
        split_ml[sp_head * 2 + 1] = l_tot;
    }
}

// 16.8 `16×` Weight-Shared 2-Row/Warp (`16` Rows/CTA) NVFP4 GEMV with `16 KiB` (`3 CTAs/SM`)
// Conflict-Free SMEM & Software-Pipelined `__ldcs` Tile Prefetch (`0-ULP`).
extern "C" __global__ void __launch_bounds__(256, 3) nc_nvfp4_gemv_b16_1680(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ W_scale2,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int B,
    int mode
) {
    constexpr int MAX_B = leansonic::verified::kNcMaxSeqSlots1680;
    constexpr int TILE_SB = leansonic::verified::kNcNvfp4B16SmemTileSb1680; // 32 superblocks = 512 elems
    __shared__ uint4 s_x0[MAX_B][TILE_SB];
    __shared__ uint4 s_x1[MAX_B][TILE_SB];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < M);
    const bool valid1 = (row1 < M);
    const int n_sb = K >> 4;
    if (B <= 0 || n_sb <= 0) return;

    const int num_k4 = (n_sb + 3) >> 2;
    const uint2* w_row0 = valid0
        ? reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row0) * (K >> 1))
        : nullptr;
    const uint2* w_row1 = valid1
        ? reinterpret_cast<const uint2*>(W_data + static_cast<uint64_t>(row1) * (K >> 1))
        : nullptr;

    float acc0[MAX_B];
    float acc1[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    const int n_u4 = K >> 3; // 2 uint4s per superblock
    const int idx64 = tid & 63;
    const int sub_row = tid >> 6; // 0..3
    const int dst_sb = idx64 >> 1;
    const int is_hi = idx64 & 1;
    const int n_tiles = (n_sb + TILE_SB - 1) >> 5;

    // Preload Tile 0 weights via `__ldcs` BEFORE Tile 0 SMEM staging + barrier!
    uint2 wv0 = make_uint2(0u, 0u);
    uint2 wv1 = make_uint2(0u, 0u);
    float sc0 = 0.0f;
    float sc1 = 0.0f;
    if (lane < n_sb) {
        if (valid0) {
            wv0 = __ldcs(&w_row0[lane]);
            sc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(W_scale, nc_swizzle_sc_off(row0, lane, num_k4)));
        }
        if (valid1) {
            wv1 = __ldcs(&w_row1[lane]);
            sc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(W_scale, nc_swizzle_sc_off(row1, lane, num_k4)));
        }
    }

    #pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int sb0 = ti * TILE_SB;
        const int g_u4 = (sb0 << 1) + idx64;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int b = pass * 4 + sub_row;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (b < B && g_u4 < n_u4) {
                const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(b) * K);
                v = nc_bf16_u4_to_f16_u4(x_row[g_u4]);
            }
            if (is_hi) {
                s_x1[b][dst_sb] = v;
            } else {
                s_x0[b][dst_sb] = v;
            }
        }
        __syncthreads();

        // Issue NEXT tile (`ti + 1`) GDDR7 weight loads BEFORE computing Tile `ti` dot products!
        const int nsb = sb0 + TILE_SB + lane;
        uint2 nwv0 = make_uint2(0u, 0u);
        uint2 nwv1 = make_uint2(0u, 0u);
        float nsc0 = 0.0f;
        float nsc1 = 0.0f;
        if (nsb < n_sb) {
            if (valid0) {
                nwv0 = __ldcs(&w_row0[nsb]);
                nsc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(W_scale, nc_swizzle_sc_off(row0, nsb, num_k4)));
            }
            if (valid1) {
                nwv1 = __ldcs(&w_row1[nsb]);
                nsc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(W_scale, nc_swizzle_sc_off(row1, nsb, num_k4)));
            }
        }

        const int sb = sb0 + lane;
        if (sb < n_sb) {
            uint4 h0_lo, h0_hi;
            nc_unpack_e2m1x16_h2_1680(wv0, h0_lo, h0_hi);
            if (valid1) {
                uint4 h1_lo, h1_hi;
                nc_unpack_e2m1x16_h2_1680(wv1, h1_lo, h1_hi);
                #pragma unroll
                for (int b = 0; b < MAX_B; ++b) {
                    if (b < B) {
                        const uint4 x0 = s_x0[b][lane];
                        const uint4 x1 = s_x1[b][lane];
                        acc0[b] = fmaf(nc_dot16_unpacked_h2_f32_1680(h0_lo, h0_hi, x0, x1), sc0, acc0[b]);
                        acc1[b] = fmaf(nc_dot16_unpacked_h2_f32_1680(h1_lo, h1_hi, x0, x1), sc1, acc1[b]);
                    }
                }
            } else if (valid0) {
                #pragma unroll
                for (int b = 0; b < MAX_B; ++b) {
                    if (b < B) {
                        const uint4 x0 = s_x0[b][lane];
                        const uint4 x1 = s_x1[b][lane];
                        acc0[b] = fmaf(nc_dot16_unpacked_h2_f32_1680(h0_lo, h0_hi, x0, x1), sc0, acc0[b]);
                    }
                }
            }
        }
        wv0 = nwv0;
        wv1 = nwv1;
        sc0 = nsc0;
        sc1 = nsc1;
        if (ti + 1 < n_tiles) {
            __syncthreads();
        }
    }

    if (valid0) {
        const float s2_0 = W_scale2[row0];
        const float s2_1 = valid1 ? W_scale2[row1] : 0.0f;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float val0 = __fmul_rn(nc_warp_sum(acc0[b]), s2_0);
                const float val1 = valid1 ? __fmul_rn(nc_warp_sum(acc1[b]), s2_1) : 0.0f;
                if (lane == 0) {
                    const uint64_t idx0 = static_cast<uint64_t>(b) * M + row0;
                    if (mode == 0) {
                        reinterpret_cast<float*>(out)[idx0] = val0;
                        if (valid1) reinterpret_cast<float*>(out)[idx0 + 1] = val1;
                    } else if (mode == 1) {
                        float* o = reinterpret_cast<float*>(out);
                        o[idx0] = __fadd_rn(o[idx0], val0);
                        if (valid1) o[idx0 + 1] = __fadd_rn(o[idx0 + 1], val1);
                    } else if (mode == 2) {
                        reinterpret_cast<uint16_t*>(out)[idx0] = nc_f32_to_bf16_rn(val0);
                        if (valid1) reinterpret_cast<uint16_t*>(out)[idx0 + 1] = nc_f32_to_bf16_rn(val1);
                    } else {
                        reinterpret_cast<uint16_t*>(out)[idx0] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(val0));
                        if (valid1) reinterpret_cast<uint16_t*>(out)[idx0 + 1] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(val1));
                    }
                }
            }
        }
    }
}

// 16.9 `16×` Weight-Shared BF16 GEMV with `8 KiB` (`4 CTAs/SM`) Conflict-Free SMEM & Pre-Barrier `__ldcs` (`0-ULP`).
extern "C" __global__ void __launch_bounds__(256, 3) nc_bf16_gemv_b16_1680(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    void* __restrict__ out,
    int M,
    int K,
    int B,
    int mode
) {
    constexpr int MAX_B = leansonic::verified::kNcMaxSeqSlots1680;
    __shared__ uint4 s_x[MAX_B][32]; // 8,192 B conflict-free SMEM

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool valid_row = (row < M);
    const int n_vec = K >> 3;
    if (B <= 0 || n_vec <= 0) return;

    const uint4* w_row = valid_row
        ? reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(row) * K)
        : nullptr;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int kv0 = 0; kv0 < n_vec; kv0 += 32) {
        const int kv = kv0 + lane;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (valid_row && kv < n_vec) {
            wv = __ldcs(&w_row[kv]);
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int b = pass * 8 + warp;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (b < B && kv < n_vec) {
                const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(b) * K);
                xv = x_row[kv];
            }
            s_x[b][lane] = xv;
        }
        __syncthreads();

        if (valid_row && kv < n_vec) {
            const float w0 = __int_as_float(static_cast<int>(wv.x << 16));
            const float w1 = __int_as_float(static_cast<int>(wv.x & 0xFFFF0000u));
            const float w2 = __int_as_float(static_cast<int>(wv.y << 16));
            const float w3 = __int_as_float(static_cast<int>(wv.y & 0xFFFF0000u));
            const float w4 = __int_as_float(static_cast<int>(wv.z << 16));
            const float w5 = __int_as_float(static_cast<int>(wv.z & 0xFFFF0000u));
            const float w6 = __int_as_float(static_cast<int>(wv.w << 16));
            const float w7 = __int_as_float(static_cast<int>(wv.w & 0xFFFF0000u));
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < B) {
                    const uint4 xv = s_x[b][lane];
                    float a = acc[b];
                    a = fmaf(w0, __int_as_float(static_cast<int>(xv.x << 16)),         a);
                    a = fmaf(w1, __int_as_float(static_cast<int>(xv.x & 0xFFFF0000u)), a);
                    a = fmaf(w2, __int_as_float(static_cast<int>(xv.y << 16)),         a);
                    a = fmaf(w3, __int_as_float(static_cast<int>(xv.y & 0xFFFF0000u)), a);
                    a = fmaf(w4, __int_as_float(static_cast<int>(xv.z << 16)),         a);
                    a = fmaf(w5, __int_as_float(static_cast<int>(xv.z & 0xFFFF0000u)), a);
                    a = fmaf(w6, __int_as_float(static_cast<int>(xv.w << 16)),         a);
                    a = fmaf(w7, __int_as_float(static_cast<int>(xv.w & 0xFFFF0000u)), a);
                    acc[b] = a;
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float val = nc_warp_sum(acc[b]);
                if (lane == 0) {
                    const uint64_t idx = static_cast<uint64_t>(b) * M + row;
                    if (mode == 0) {
                        reinterpret_cast<float*>(out)[idx] = val;
                    } else if (mode == 1) {
                        reinterpret_cast<float*>(out)[idx] += val;
                    } else if (mode == 2) {
                        reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(val);
                    } else {
                        reinterpret_cast<uint16_t*>(out)[idx] = nc_f32_to_bf16_rn(nc_clamped_relu2_16(val));
                    }
                }
            }
        }
    }
}

// 16.10 Single-warp `O(1)` Direct-Table `__shared__` MoE Expert Group Deduplication (`B <= 16`, `MAX_GROUP_K = 3`).
// Packs `(k_act << 24) | (pair2 << 16) | (pair1 << 8) | pair0` where `pair = (b << 4) | s` (`<= 160` groups, `< 2 us`).
extern "C" __global__ void nc_moe_group_dedup_b16_1680(
    const int* __restrict__ slot_ids,      // [B * 10] I32
    int* __restrict__ uniq_ids,            // [B * 10] I32 (-1 for unused tail)
    uint32_t* __restrict__ uniq_packed,    // [B * 10] U32
    int B
) {
    constexpr int MAX_G = leansonic::verified::kNcMoeDedupMaxGroupsB16_1680; // 160
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680;     // 3
    const int lane = threadIdx.x;
    const int n = B * kNcMoeTopK;
    if (n <= 0 || n > MAX_G) return;

    __shared__ int s_in[MAX_G];
    __shared__ int s_ids[MAX_G];
    __shared__ uint32_t s_pack[MAX_G];
    __shared__ int16_t s_open_grp[kNcMoeExperts]; // 512 x 2 B = 1,024 B O(1) open-group table
    __shared__ int s_ucnt;

    #pragma unroll
    for (int base = 0; base < kNcMoeExperts; base += 64) {
        *reinterpret_cast<uint32_t*>(&s_open_grp[base + lane * 2]) = 0xFFFFFFFFu;
    }
    for (int idx = lane; idx < n; idx += 32) {
        s_in[idx] = slot_ids[idx];
    }
    __syncwarp();

    if (lane == 0) {
        int u_cnt = 0;
        for (int i = 0; i < n; ++i) {
            const int eid = s_in[i];
            if (eid < 0 || eid >= kNcMoeExperts) continue;
            const int b = i / kNcMoeTopK;
            const int s = i - b * kNcMoeTopK;
            const uint32_t pair_byte = static_cast<uint32_t>((b << 4) | s);
            int g = static_cast<int>(s_open_grp[eid]);
            if (g < 0) {
                g = u_cnt++;
                s_ids[g] = eid;
                s_pack[g] = (1u << 24) | pair_byte;
                s_open_grp[eid] = static_cast<int16_t>(g);
            } else {
                const uint32_t pack = s_pack[g];
                const uint32_t k_old = pack >> 24;
                const uint32_t k_new = k_old + 1u;
                s_pack[g] = (pack & 0x00FFFFFFu)
                    | (pair_byte << (k_old * 8u))
                    | (k_new << 24);
                if (k_new >= static_cast<uint32_t>(MAX_K)) {
                    s_open_grp[eid] = -1;
                }
            }
        }
        s_ucnt = u_cnt;
    }
    __syncwarp();

    const int u_cnt = s_ucnt;
    for (int idx = lane; idx < n; idx += 32) {
        uniq_ids[idx]    = (idx < u_cnt) ? s_ids[idx] : -1;
        uniq_packed[idx] = (idx < u_cnt) ? s_pack[idx] : 0u;
    }
}

// 16.11 Deduplicated NVFP4 MoE W1 for `B <= 16` (`MAX_GROUP_K = 3`, `4` Rows/Half-Warp = `32` Rows/CTA,
// `grid = (128, B * 10)`, Conflict-Free Split SMEM + Hoisted E2M1 Unpack + Pre-Barrier `__ldcs`, `0-ULP`).
extern "C" __global__ void nc_moe_nvfp4_w1_dedup_b16_1680(
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const float* __restrict__ w1_scale2,
    const float* __restrict__ gate_down_f32, // [B, 1280] F32
    const int* __restrict__ uniq_ids,        // [B * 10]
    const uint32_t* __restrict__ uniq_packed,// [B * 10]
    uint16_t* __restrict__ mid_f16           // [B, 10, 4096] FP16
) {
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680; // 3
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t packed = uniq_packed[u];
    const int k_act = static_cast<int>((packed >> 24) & 0x3u);
    int active_b[MAX_K];
    int active_s[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const uint32_t pb = (packed >> (k * 8)) & 0xFFu;
        active_b[k] = static_cast<int>(pb >> 4);
        active_s[k] = static_cast<int>(pb & 0xFu);
    }

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const int row_base = blockIdx.x * 32 + hw * 4;

    // Preload `it = 0` weights across all 4 rows (`32 B`/thread) BEFORE SMEM staging + barrier!
    uint2 wv_pre[4];
    float sc_pre[4];
    float s2 = 0.0f;
    if (row_base < kNcMoeHiddenDim) {
        s2 = w1_scale2[eid];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint64_t ridx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + (row_base + r);
            const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + ridx * 384);
            wv_pre[r] = __ldcs(&w_row[lane]);
            sc_pre[r] = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w1_scale, static_cast<size_t>(ridx) * 24 + static_cast<size_t>(lane >> 1)));
        }
    }

    __shared__ uint4 s_x0[MAX_K][48]; // 2,304 B conflict-free SMEM
    __shared__ uint4 s_x1[MAX_K][48]; // 2,304 B conflict-free SMEM (total 4,608 B)
    if (tid < 96) {
        const int sb_s = tid >> 1;
        const int hi_s = tid & 1;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                const float4* x4 = reinterpret_cast<const float4*>(
                    gate_down_f32 + static_cast<size_t>(active_b[k]) * 1280 + kNcMoeExperts);
                const float4 f0 = x4[tid * 2];
                const float4 f1 = x4[tid * 2 + 1];
                uint4 h;
                h.x = static_cast<uint32_t>(nc_f32_to_f16_rn(f0.x)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f0.y)) << 16);
                h.y = static_cast<uint32_t>(nc_f32_to_f16_rn(f0.z)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f0.w)) << 16);
                h.z = static_cast<uint32_t>(nc_f32_to_f16_rn(f1.x)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f1.y)) << 16);
                h.w = static_cast<uint32_t>(nc_f32_to_f16_rn(f1.z)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f1.w)) << 16);
                if (hi_s) {
                    s_x1[k][sb_s] = h;
                } else {
                    s_x0[k][sb_s] = h;
                }
            }
        }
    }
    __syncthreads();

    if (row_base >= kNcMoeHiddenDim) return;

    float acc[4][MAX_K];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) acc[r][k] = 0.0f;
    }

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int sb = it * 16 + lane;
        uint2 nwv[4];
        float nsc[4];
        if (it + 1 < 3) {
            const int nsb = (it + 1) * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint64_t ridx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + (row_base + r);
                const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + ridx * 384);
                nwv[r] = __ldcs(&w_row[nsb]);
                nsc[r] = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w1_scale, static_cast<size_t>(ridx) * 24 + static_cast<size_t>(nsb >> 1)));
            }
        }
        uint4 x0_k[MAX_K];
        uint4 x1_k[MAX_K];
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                x0_k[k] = s_x0[k][sb];
                x1_k[k] = s_x1[k][sb];
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint4 h_lo, h_hi;
            nc_unpack_e2m1x16_h2_1680(wv_pre[r], h_lo, h_hi);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                if (k < k_act) {
                    acc[r][k] = fmaf(nc_dot16_unpacked_h2_f32_1680(h_lo, h_hi, x0_k[k], x1_k[k]), sc_pre[r], acc[r][k]);
                }
            }
            if (it + 1 < 3) {
                wv_pre[r] = nwv[r];
                sc_pre[r] = nsc[r];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const size_t base_out = (static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim + row_base;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sum = nc_halfwarp_sum(acc[r][k]);
                if (lane == 0) {
                    mid_f16[base_out + r] = nc_f32_to_f16_rn(nc_clamped_relu2_16(sum * s2));
                }
            }
        }
    }
}

// 16.12 Deduplicated NVFP4 MoE W2 for `B <= 16` (`MAX_GROUP_K = 3`, `2` Rows/Warp = `16` Rows/CTA,
// `grid = (48, B * 10)`, `24,576 B <= 31,744 B` -> `2 CTAs/SM`, Conflict-Free `[3][4][128]` SMEM + Hoisted E2M1 Unpack, `0-ULP`).
extern "C" __global__ void __launch_bounds__(256, 2) nc_moe_nvfp4_w2_dedup_b16_1680(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    const uint16_t* __restrict__ mid_f16,     // [B, 10, 4096] FP16
    const int* __restrict__ uniq_ids,         // [B * 10]
    const uint32_t* __restrict__ uniq_packed, // [B * 10]
    const float* __restrict__ top_weights,    // [B, 10]
    float* __restrict__ part_f32              // [B, 10, 768] F32
) {
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680; // 3
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t packed = uniq_packed[u];
    const int k_act = static_cast<int>((packed >> 24) & 0x3u);
    int active_b[MAX_K];
    int active_s[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const uint32_t pb = (packed >> (k * 8)) & 0xFFu;
        active_b[k] = static_cast<int>(pb >> 4);
        active_s[k] = static_cast<int>(pb & 0xFu);
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;

    // Preload `bi = 0` (`2` rows x `16 B` = `32 B`/thread) BEFORE `s_mid` staging + `__syncthreads()`!
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
    float sc0 = 0.0f;
    float sc1 = 0.0f;
    float s2 = 0.0f;
    const uint64_t ridx0 = static_cast<uint64_t>(eid) * kNcMoeLatentDim + row0;
    const uint64_t ridx1 = ridx0 + 1;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w2_data + ridx0 * 2048);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w2_data + ridx1 * 2048);
    const size_t s_base0 = static_cast<size_t>(ridx0) * 128;
    const size_t s_base1 = static_cast<size_t>(ridx1) * 128;
    if (row0 < kNcMoeLatentDim) {
        wv0 = __ldcs(&w_row0[lane]);
        wv1 = __ldcs(&w_row1[lane]);
        sc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base0 + static_cast<size_t>(lane)));
        sc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base1 + static_cast<size_t>(lane)));
        s2 = w2_scale2[eid];
    }

    // Exact `3 * 4 * 128 * 16 B = 24,576 B <= 31,744 B` conflict-free static SMEM (`2 CTAs/SM <= 64 KiB` cliff!)
    __shared__ uint4 s_mid[MAX_K][4][128];
    const int c0 = tid & 3;
    const int b0 = tid >> 2;
    const int t2 = tid + 256;
    const int c1 = t2 & 3;
    const int b1 = t2 >> 2;
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const uint4* mid_src = reinterpret_cast<const uint4*>(
                mid_f16 + (static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim);
            s_mid[k][c0][b0] = mid_src[tid];
            s_mid[k][c1][b1] = mid_src[t2];
        }
    }
    __syncthreads();

    if (row0 >= kNcMoeLatentDim) return;

    float acc0[MAX_K] = {0.0f, 0.0f, 0.0f};
    float acc1[MAX_K] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = bi * 32 + lane;
        uint4 nwv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nwv1 = make_uint4(0u, 0u, 0u, 0u);
        float nsc0 = 0.0f;
        float nsc1 = 0.0f;
        if (bi + 1 < 4) {
            const int nblk = (bi + 1) * 32 + lane;
            nwv0 = __ldcs(&w_row0[nblk]);
            nwv1 = __ldcs(&w_row1[nblk]);
            nsc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base0 + static_cast<size_t>(nblk)));
            nsc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base1 + static_cast<size_t>(nblk)));
        }

        uint4 h0_0, h0_1, h0_2, h0_3;
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv0.x, wv0.y), h0_0, h0_1);
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv0.z, wv0.w), h0_2, h0_3);
        uint4 h1_0, h1_1, h1_2, h1_3;
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv1.x, wv1.y), h1_0, h1_1);
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv1.z, wv1.w), h1_2, h1_3);

        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                const uint4 m0 = s_mid[k][0][blk];
                const uint4 m1 = s_mid[k][1][blk];
                const uint4 m2 = s_mid[k][2][blk];
                const uint4 m3 = s_mid[k][3][blk];
                const float d00 = nc_dot16_unpacked_h2_f32_1680(h0_0, h0_1, m0, m1);
                const float d01 = nc_dot16_unpacked_h2_f32_1680(h0_2, h0_3, m2, m3);
                acc0[k] = fmaf(d00 + d01, sc0, acc0[k]);
                const float d10 = nc_dot16_unpacked_h2_f32_1680(h1_0, h1_1, m0, m1);
                const float d11 = nc_dot16_unpacked_h2_f32_1680(h1_2, h1_3, m2, m3);
                acc1[k] = fmaf(d10 + d11, sc1, acc1[k]);
            }
        }
        if (bi + 1 < 4) {
            wv0 = nwv0;
            wv1 = nwv1;
            sc0 = nsc0;
            sc1 = nsc1;
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const float sum0 = nc_warp_sum(acc0[k]);
            const float sum1 = nc_warp_sum(acc1[k]);
            if (lane == 0) {
                const int b = active_b[k];
                const int s = active_s[k];
                const float ws = top_weights[b * kNcMoeTopK + s] * s2;
                const size_t base_out = (static_cast<size_t>(b) * kNcMoeTopK + s) * kNcMoeLatentDim + row0;
                part_f32[base_out]     = sum0 * ws;
                part_f32[base_out + 1] = sum1 * ws;
            }
        }
    }
}

// ============================================================================
// 17. Wave 2 (`#1702`, `#1715`, `#1716`, `#1724`):
//     - `B <= 32` 9-bit `MAX_GROUP_K = 3` (`2 CTAs/SM`) MoE Dedup (Resident + Offloaded)
//     - `#1724` 5-Warp (`160`-thread) Leader-Rank Parallel MoE Dedup (`5 <= B <= 16`)
//     - `#1702` Multi-Slot (`C <= 16`) Independent-KV Row-Parallel INT8 DSA Indexer
// ============================================================================

// 17.1 Single-warp `O(1)` Direct-Table MoE Expert Group Deduplication for `1 <= B <= 32` (`MAX_GROUP_K = 3`).
// Encodes each `(b, s)` (`b < 32, s < 10`) in `9` bits `(b << 4) | s` (`< 512`) and `k_act` (`1..3`) at bit 27
// (`29 <= 32` bits total), skipping offloaded cold CPU slots (`eid < 0`).
extern "C" __global__ void nc_moe_group_dedup_b32_1716(
    const int* __restrict__ slot_ids,      // [B * 10] I32 (`-1` => cold CPU expert)
    int* __restrict__ uniq_ids,            // [B * 10] I32 (`-1` for unused tail)
    uint32_t* __restrict__ uniq_packed,    // [B * 10] U32
    int B
) {
    constexpr int MAX_G = leansonic::verified::kNcMoeDedupMaxGroupsB32_1716; // 320
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680;     // 3
    constexpr uint32_t PAIR_BITS  = leansonic::verified::kNcMoeDedupPairBitsB32_1716;   // 9u
    constexpr uint32_t CNT_SHIFT  = leansonic::verified::kNcMoeDedupCountShiftB32_1716; // 27u
    constexpr uint32_t LOW27_MASK = leansonic::verified::kNcMoeDedupLow27MaskB32_1716;  // 0x07FFFFFFu
    const int lane = threadIdx.x;
    const int n = B * kNcMoeTopK;
    if (n <= 0 || n > MAX_G) return;

    __shared__ int s_in[MAX_G];
    __shared__ int s_ids[MAX_G];
    __shared__ uint32_t s_pack[MAX_G];
    __shared__ int16_t s_open_grp[kNcMoeExperts];
    __shared__ int s_ucnt;

    #pragma unroll
    for (int base = 0; base < kNcMoeExperts; base += 64) {
        *reinterpret_cast<uint32_t*>(&s_open_grp[base + lane * 2]) = 0xFFFFFFFFu;
    }
    for (int idx = lane; idx < n; idx += 32) {
        s_in[idx] = slot_ids[idx];
    }
    __syncwarp();

    if (lane == 0) {
        int u_cnt = 0;
        for (int i = 0; i < n; ++i) {
            const int eid = s_in[i];
            if (eid < 0 || eid >= kNcMoeExperts) continue;
            const int b = i / kNcMoeTopK;
            const int s = i - b * kNcMoeTopK;
            const uint32_t pair9 = static_cast<uint32_t>((b << 4) | s);
            int g = static_cast<int>(s_open_grp[eid]);
            if (g < 0) {
                g = u_cnt++;
                s_ids[g] = eid;
                s_pack[g] = (1u << CNT_SHIFT) | pair9;
                s_open_grp[eid] = static_cast<int16_t>(g);
            } else {
                const uint32_t pack = s_pack[g];
                const uint32_t k_old = pack >> CNT_SHIFT;
                const uint32_t k_new = k_old + 1u;
                s_pack[g] = (pack & LOW27_MASK)
                    | (pair9 << (k_old * PAIR_BITS))
                    | (k_new << CNT_SHIFT);
                if (k_new >= static_cast<uint32_t>(MAX_K)) {
                    s_open_grp[eid] = -1;
                }
            }
        }
        s_ucnt = u_cnt;
    }
    __syncwarp();

    const int u_cnt = s_ucnt;
    for (int idx = lane; idx < n; idx += 32) {
        uniq_ids[idx]    = (idx < u_cnt) ? s_ids[idx] : -1;
        uniq_packed[idx] = (idx < u_cnt) ? s_pack[idx] : 0u;
    }
}

// 17.2 Deduplicated NVFP4 MoE W1 for `B <= 32` (`MAX_GROUP_K = 3`, `9`-bit `(b << 4) | s` pairs, `0-ULP`).
extern "C" __global__ void nc_moe_nvfp4_w1_dedup_b32_1716(
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    const float* __restrict__ w1_scale2,
    const float* __restrict__ gate_down_f32, // [B, 1280] F32
    const int* __restrict__ uniq_ids,        // [B * 10]
    const uint32_t* __restrict__ uniq_packed,// [B * 10]
    uint16_t* __restrict__ mid_f16           // [B, 10, 4096] FP16
) {
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680; // 3
    constexpr uint32_t PAIR_BITS = leansonic::verified::kNcMoeDedupPairBitsB32_1716;
    constexpr uint32_t PAIR_MASK = leansonic::verified::kNcMoeDedupPairMaskB32_1716;
    constexpr uint32_t CNT_SHIFT = leansonic::verified::kNcMoeDedupCountShiftB32_1716;
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t packed = uniq_packed[u];
    const int k_act = static_cast<int>((packed >> CNT_SHIFT) & 0x3u);
    int active_b[MAX_K];
    int active_s[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const uint32_t pb = (packed >> (static_cast<uint32_t>(k) * PAIR_BITS)) & PAIR_MASK;
        active_b[k] = static_cast<int>(pb >> 4);
        active_s[k] = static_cast<int>(pb & 0xFu);
    }

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane = tid & 15;
    const int row_base = blockIdx.x * 32 + hw * 4;

    uint2 wv_pre[4];
    float sc_pre[4];
    float s2 = 0.0f;
    if (row_base < kNcMoeHiddenDim) {
        s2 = w1_scale2[eid];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint64_t ridx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + (row_base + r);
            const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + ridx * 384);
            wv_pre[r] = __ldcs(&w_row[lane]);
            sc_pre[r] = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w1_scale, static_cast<size_t>(ridx) * 24 + static_cast<size_t>(lane >> 1)));
        }
    }

    __shared__ uint4 s_x0[MAX_K][48];
    __shared__ uint4 s_x1[MAX_K][48];
    if (tid < 96) {
        const int sb_s = tid >> 1;
        const int hi_s = tid & 1;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                const float4* x4 = reinterpret_cast<const float4*>(
                    gate_down_f32 + static_cast<size_t>(active_b[k]) * 1280 + kNcMoeExperts);
                const float4 f0 = x4[tid * 2];
                const float4 f1 = x4[tid * 2 + 1];
                uint4 h;
                h.x = static_cast<uint32_t>(nc_f32_to_f16_rn(f0.x)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f0.y)) << 16);
                h.y = static_cast<uint32_t>(nc_f32_to_f16_rn(f0.z)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f0.w)) << 16);
                h.z = static_cast<uint32_t>(nc_f32_to_f16_rn(f1.x)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f1.y)) << 16);
                h.w = static_cast<uint32_t>(nc_f32_to_f16_rn(f1.z)) | (static_cast<uint32_t>(nc_f32_to_f16_rn(f1.w)) << 16);
                if (hi_s) {
                    s_x1[k][sb_s] = h;
                } else {
                    s_x0[k][sb_s] = h;
                }
            }
        }
    }
    __syncthreads();

    if (row_base >= kNcMoeHiddenDim) return;

    float acc[4][MAX_K];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) acc[r][k] = 0.0f;
    }

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int sb = it * 16 + lane;
        uint2 nwv[4];
        float nsc[4];
        if (it + 1 < 3) {
            const int nsb = (it + 1) * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint64_t ridx = static_cast<uint64_t>(eid) * kNcMoeHiddenDim + (row_base + r);
                const uint2* w_row = reinterpret_cast<const uint2*>(w1_data + ridx * 384);
                nwv[r] = __ldcs(&w_row[nsb]);
                nsc[r] = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w1_scale, static_cast<size_t>(ridx) * 24 + static_cast<size_t>(nsb >> 1)));
            }
        }
        uint4 x0_k[MAX_K];
        uint4 x1_k[MAX_K];
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                x0_k[k] = s_x0[k][sb];
                x1_k[k] = s_x1[k][sb];
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint4 h_lo, h_hi;
            nc_unpack_e2m1x16_h2_1680(wv_pre[r], h_lo, h_hi);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                if (k < k_act) {
                    acc[r][k] = fmaf(nc_dot16_unpacked_h2_f32_1680(h_lo, h_hi, x0_k[k], x1_k[k]), sc_pre[r], acc[r][k]);
                }
            }
            if (it + 1 < 3) {
                wv_pre[r] = nwv[r];
                sc_pre[r] = nsc[r];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const size_t base_out = (static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim + row_base;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float sum = nc_halfwarp_sum(acc[r][k]);
                if (lane == 0) {
                    mid_f16[base_out + r] = nc_f32_to_f16_rn(nc_clamped_relu2_16(sum * s2));
                }
            }
        }
    }
}

// 17.3 Deduplicated NVFP4 MoE W2 for `B <= 32` (`MAX_GROUP_K = 3`, `24,576 B <= 31,744 B` -> `2 CTAs/SM`, `0-ULP`).
extern "C" __global__ void __launch_bounds__(256, 2) nc_moe_nvfp4_w2_dedup_b32_1716(
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    const uint16_t* __restrict__ mid_f16,     // [B, 10, 4096] FP16
    const int* __restrict__ uniq_ids,         // [B * 10]
    const uint32_t* __restrict__ uniq_packed, // [B * 10]
    const float* __restrict__ top_weights,    // [B, 10]
    float* __restrict__ part_f32              // [B, 10, 768] F32
) {
    constexpr int MAX_K = leansonic::verified::kNcMoeDedupMaxGroupK1680; // 3
    constexpr uint32_t PAIR_BITS = leansonic::verified::kNcMoeDedupPairBitsB32_1716;
    constexpr uint32_t PAIR_MASK = leansonic::verified::kNcMoeDedupPairMaskB32_1716;
    constexpr uint32_t CNT_SHIFT = leansonic::verified::kNcMoeDedupCountShiftB32_1716;
    const int u = blockIdx.y;
    const int eid = uniq_ids[u];
    if (eid < 0) return;

    const uint32_t packed = uniq_packed[u];
    const int k_act = static_cast<int>((packed >> CNT_SHIFT) & 0x3u);
    int active_b[MAX_K];
    int active_s[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const uint32_t pb = (packed >> (static_cast<uint32_t>(k) * PAIR_BITS)) & PAIR_MASK;
        active_b[k] = static_cast<int>(pb >> 4);
        active_s[k] = static_cast<int>(pb & 0xFu);
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;

    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
    float sc0 = 0.0f;
    float sc1 = 0.0f;
    float s2 = 0.0f;
    const uint64_t ridx0 = static_cast<uint64_t>(eid) * kNcMoeLatentDim + row0;
    const uint64_t ridx1 = ridx0 + 1;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w2_data + ridx0 * 2048);
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w2_data + ridx1 * 2048);
    const size_t s_base0 = static_cast<size_t>(ridx0) * 128;
    const size_t s_base1 = static_cast<size_t>(ridx1) * 128;
    if (row0 < kNcMoeLatentDim) {
        wv0 = __ldcs(&w_row0[lane]);
        wv1 = __ldcs(&w_row1[lane]);
        sc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base0 + static_cast<size_t>(lane)));
        sc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base1 + static_cast<size_t>(lane)));
        s2 = w2_scale2[eid];
    }

    __shared__ uint4 s_mid[MAX_K][4][128];
    const int c0 = tid & 3;
    const int b0 = tid >> 2;
    const int t2 = tid + 256;
    const int c1 = t2 & 3;
    const int b1 = t2 >> 2;
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const uint4* mid_src = reinterpret_cast<const uint4*>(
                mid_f16 + (static_cast<size_t>(active_b[k]) * kNcMoeTopK + active_s[k]) * kNcMoeHiddenDim);
            s_mid[k][c0][b0] = mid_src[tid];
            s_mid[k][c1][b1] = mid_src[t2];
        }
    }
    __syncthreads();

    if (row0 >= kNcMoeLatentDim) return;

    float acc0[MAX_K] = {0.0f, 0.0f, 0.0f};
    float acc1[MAX_K] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = bi * 32 + lane;
        uint4 nwv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nwv1 = make_uint4(0u, 0u, 0u, 0u);
        float nsc0 = 0.0f;
        float nsc1 = 0.0f;
        if (bi + 1 < 4) {
            const int nblk = (bi + 1) * 32 + lane;
            nwv0 = __ldcs(&w_row0[nblk]);
            nwv1 = __ldcs(&w_row1[nblk]);
            nsc0 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base0 + static_cast<size_t>(nblk)));
            nsc1 = nc_ue4m3_to_f32(nc_load_u8_via_u32_1680(w2_scale, s_base1 + static_cast<size_t>(nblk)));
        }

        uint4 h0_0, h0_1, h0_2, h0_3;
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv0.x, wv0.y), h0_0, h0_1);
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv0.z, wv0.w), h0_2, h0_3);
        uint4 h1_0, h1_1, h1_2, h1_3;
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv1.x, wv1.y), h1_0, h1_1);
        nc_unpack_e2m1x16_h2_1680(make_uint2(wv1.z, wv1.w), h1_2, h1_3);

        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            if (k < k_act) {
                const uint4 m0 = s_mid[k][0][blk];
                const uint4 m1 = s_mid[k][1][blk];
                const uint4 m2 = s_mid[k][2][blk];
                const uint4 m3 = s_mid[k][3][blk];
                const float d00 = nc_dot16_unpacked_h2_f32_1680(h0_0, h0_1, m0, m1);
                const float d01 = nc_dot16_unpacked_h2_f32_1680(h0_2, h0_3, m2, m3);
                acc0[k] = fmaf(d00 + d01, sc0, acc0[k]);
                const float d10 = nc_dot16_unpacked_h2_f32_1680(h1_0, h1_1, m0, m1);
                const float d11 = nc_dot16_unpacked_h2_f32_1680(h1_2, h1_3, m2, m3);
                acc1[k] = fmaf(d10 + d11, sc1, acc1[k]);
            }
        }
        if (bi + 1 < 4) {
            wv0 = nwv0;
            wv1 = nwv1;
            sc0 = nsc0;
            sc1 = nsc1;
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        if (k < k_act) {
            const float sum0 = nc_warp_sum(acc0[k]);
            const float sum1 = nc_warp_sum(acc1[k]);
            if (lane == 0) {
                const int b = active_b[k];
                const int s = active_s[k];
                const float ws = top_weights[b * kNcMoeTopK + s] * s2;
                const size_t base_out = (static_cast<size_t>(b) * kNcMoeTopK + s) * kNcMoeLatentDim + row0;
                part_f32[base_out]     = sum0 * ws;
                part_f32[base_out + 1] = sum1 * ws;
            }
        }
    }
}

// 17.4 Issue `#1724`: 5-Warp (`160`-thread) Parallel Leader-Rank MoE Group Deduplication (`5 <= B <= 16`).
// Eliminates the 160-step serial `lane == 0` loop in `nc_moe_group_dedup_b16_1680` using `__match_any_sync`
// + `rank % 3 == 0` `__ballot_sync` leader indexing (`10,260 B <= 31,744 B` SMEM, zero atomics, `0-ULP`
// bit-identical `(uniq_ids, uniq_packed)` including unused tail `(-1, 0u)` vs `nc_moe_group_dedup_b16_1680`).
extern "C" __global__ void __launch_bounds__(160, 2) nc_moe_group_dedup_b16_5warp_1724(
    const int* __restrict__ slot_ids,      // [B * 10] I32
    int* __restrict__ uniq_ids,            // [B * 10] I32 (-1 for unused tail)
    uint32_t* __restrict__ uniq_packed,    // [B * 10] U32
    int B
) {
    constexpr int MAX_G    = leansonic::verified::kNcMoeDedupMaxGroupsB16_1680; // 160
    constexpr int MAX_K    = leansonic::verified::kNcMoeDedupMaxGroupK1680;     // 3
    constexpr int WARPS    = leansonic::verified::kNcMoeDedup5WarpWarps1724;    // 5
    constexpr int THREADS  = leansonic::verified::kNcMoeDedup5WarpThreads1724;  // 160
    constexpr int SENTINEL = leansonic::verified::kNcMoeDedup5WarpSentinel1724; // 512

    const int n = B * kNcMoeTopK;
    if (n <= 0 || n > MAX_G) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_m[WARPS][kNcMoeExperts]; // 10,240 B
    __shared__ uint32_t s_leaders[WARPS];          // 20 B

    for (int idx = tid; idx < WARPS * kNcMoeExperts; idx += THREADS) {
        (&s_m[0][0])[idx] = 0u;
    }
    const int raw_eid = (tid < n) ? slot_ids[tid] : -1;
    const bool valid = (raw_eid >= 0 && raw_eid < kNcMoeExperts);
    const int key = valid ? raw_eid : SENTINEL;
    __syncthreads();

    const uint32_t match_mask = __match_any_sync(0xFFFFFFFFu, key);
    const int first_lane = __ffs(static_cast<int>(match_mask)) - 1;
    if (valid && lane == first_lane) {
        s_m[warp][key] = match_mask;
    }
    __syncthreads();

    bool is_leader = false;
    if (valid) {
        const uint32_t lower_mask = (1u << lane) - 1u;
        int rank = __popc(match_mask & lower_mask);
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            if (j < warp) {
                rank += __popc(s_m[j][key]);
            }
        }
        is_leader = ((rank % MAX_K) == 0);
    }
    const uint32_t leader_mask = __ballot_sync(0xFFFFFFFFu, is_leader);
    if (lane == 0) {
        s_leaders[warp] = leader_mask;
    }
    __syncthreads();

    int total_leaders = 0;
    #pragma unroll
    for (int j = 0; j < WARPS; ++j) {
        total_leaders += __popc(s_leaders[j]);
    }

    if (is_leader) {
        const uint32_t lower_mask = (1u << lane) - 1u;
        int g = __popc(leader_mask & lower_mask);
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            if (j < warp) {
                g += __popc(s_leaders[j]);
            }
        }
        uint32_t packed = 0u;
        uint32_t k_cnt = 0u;
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            if (j >= warp && k_cnt < static_cast<uint32_t>(MAX_K)) {
                uint32_t t = (j == warp) ? (match_mask & (~0u << lane)) : s_m[j][key];
                while (t != 0u && k_cnt < static_cast<uint32_t>(MAX_K)) {
                    const int bit = __ffs(static_cast<int>(t)) - 1;
                    const int pos = (j << 5) + bit;
                    const int pb_b = pos / kNcMoeTopK;
                    const int pb_s = pos - pb_b * kNcMoeTopK;
                    const uint32_t pair_byte = static_cast<uint32_t>((pb_b << 4) | pb_s);
                    packed |= (pair_byte << (k_cnt * 8u));
                    ++k_cnt;
                    t &= (t - 1u);
                }
            }
        }
        uniq_ids[g] = key;
        uniq_packed[g] = packed | (k_cnt << 24);
    }
    if (tid >= total_leaders && tid < n) {
        uniq_ids[tid] = -1;
        uniq_packed[tid] = 0u;
    }
}

// 17.5 Issue `#1702`: Multi-Slot (`C <= 16`) Independent-KV Row-Parallel INT8 DSA Indexer Pass 1.
// Preserves `0-ULP` instruction-exact `mma.sync.m16n8k16` & head-reduction parity with single-row
// `nc_dsa_indexer_scores_hist_batch_int8(..., pb = 1)` while reading each row `t`'s physical slot KV
// `flat = slot_ids[t] * 8 + dsa_idx` in a single `grid = (ceil(max_len / 256), B)` launch (`+0 B` VRAM).
extern "C" __global__ void nc_dsa_indexer_scores_hist_multislot_int8_1702(
    const float* __restrict__ q_idx,          // [B, 4, 128] F32
    const float* __restrict__ w_idx,          // [B, 4] F32
    const uint64_t* __restrict__ idx_k_ptrs,  // [max_slots * 8] -> int8_t[max_ctx, 128]
    const uint64_t* __restrict__ iks_ptrs,    // [max_slots * 8] -> float[max_ctx]
    const int* __restrict__ slot_ids,         // [B] I32
    const int* __restrict__ slot_pos,         // [B] I32
    float* __restrict__ scores,               // [B, score_stride] F32
    uint32_t* __restrict__ hist,              // [B, 2048] U32 (zeroed before launch)
    int dsa_idx,
    int B,
    int score_stride
) {
    const int row_t = blockIdx.y;
    if (row_t >= B) return;
    const int seq_len = slot_pos[row_t] + 1;
    if (seq_len <= kNcDsaTopK) return;
    const int t_cta_base = blockIdx.x * leansonic::verified::kNcDsaMsPass1KeysPerCta1702;
    if (t_cta_base >= seq_len) return;

    const int slot = slot_ids[row_t];
    const int flat = slot * leansonic::verified::kNcDsaLayers1680 + dsa_idx;
    const int8_t* __restrict__ idx_k_i8 = reinterpret_cast<const int8_t*>(idx_k_ptrs[flat]);
    const float* __restrict__ idx_k_scale = reinterpret_cast<const float*>(iks_ptrs[flat]);

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int g = lane >> 2;     // 0..7
    const int t_lane = lane & 3; // 0..3

    __shared__ uint16_t s_q[16][136];
    __shared__ uint16_t s_k[32][136];
    __shared__ float s_w[4];
    __shared__ float s_ksc[32];
    __shared__ float s_dots[16][32];

    for (int idx = tid; idx < 16 * 128; idx += 128) {
        const int row = idx >> 7;
        const int d = idx & 127;
        const int qb = row >> 2;
        const float v = (qb == 0)
            ? q_idx[(static_cast<size_t>(row_t) * 4 + (row & 3)) * 128 + d]
            : 0.0f;
        s_q[row][d] = nc_f32_to_f16_rn(v);
    }
    if (tid < 4) {
        s_w[tid] = w_idx[static_cast<size_t>(row_t) * 4 + tid] * kNcIdxWScale;
    }
    __syncthreads();

    for (int sub = 0; sub < 8; ++sub) {
        const int t_base = t_cta_base + sub * 32;
        if (t_base >= seq_len) break;
        const int live_k = min(32, seq_len - t_base);

        if (tid < 32) {
            s_ksc[tid] = (tid < live_k) ? idx_k_scale[t_base + tid] : 0.0f;
        }
        for (int row = warp; row < 32; row += 4) {
            uint2* dst = reinterpret_cast<uint2*>(&s_k[row][lane * 4]);
            if (row < live_k) {
                const int pos = t_base + row;
                const uint32_t k4 = reinterpret_cast<const uint32_t*>(idx_k_i8 + static_cast<size_t>(pos) * 128)[lane];
                uint32_t h01, h23;
                nc_i8x4_to_f16x4(k4, h01, h23);
                *dst = make_uint2(h01, h23);
            } else {
                *dst = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        const int k_row_base = warp * 8;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            const void* pa = &s_q[lane & 15][ks + ((lane >> 4) * 8)];
            const void* pb = &s_k[k_row_base + (lane & 7)][ks + (((lane >> 3) & 1) * 8)];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pa))) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(pb))) : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        s_dots[g][k_row_base + 2 * t_lane]         = c0;
        s_dots[g][k_row_base + 2 * t_lane + 1]     = c1;
        s_dots[g + 8][k_row_base + 2 * t_lane]     = c2;
        s_dots[g + 8][k_row_base + 2 * t_lane + 1] = c3;
        __syncthreads();

        if (warp == 0) {
            const int k_pos = t_base + lane;
            if (k_pos < seq_len) {
                float tot = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float d = s_dots[h][lane];
                    if (d > 0.0f) tot = fmaf(s_w[h], d, tot);
                }
                tot *= s_ksc[lane];
                scores[static_cast<size_t>(row_t) * score_stride + k_pos] = tot;
                const uint32_t bin = nc_float_to_sortable_u32(tot) >> 21;
                atomicAdd(&hist[static_cast<size_t>(row_t) * 2048 + bin], 1u);
            }
        }
        __syncthreads();
    }
}

// 17.6 Issue `#1702`: Multi-Slot (`C <= 16`) Independent-KV Row-Parallel Top-2048 Select Pass 2.
// Uses per-row `seq_len = slot_pos[b] + 1`, leaves short rows (`seq_len <= 2048`) untouched, and writes
// deterministic ascending-tie-break Top-2048 indices directly into `topk_b16[b]` (`grid = B, block = 256`).
extern "C" __global__ void nc_dsa_topk2048_select_multislot_1702(
    const float* __restrict__ scores,    // [B, score_stride] F32
    const uint32_t* __restrict__ hist,   // [B, 2048] U32
    const int* __restrict__ slot_pos,    // [B] I32
    int* __restrict__ topk_idx,          // [B, 2048] I32
    int B,
    int score_stride
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int seq_len = slot_pos[b] + 1;
    if (seq_len <= kNcDsaTopK) return;

    const int tid = threadIdx.x;
    int* out_row = topk_idx + static_cast<size_t>(b) * kNcDsaTopK;
    const uint32_t* hist_row = hist + static_cast<size_t>(b) * 2048;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_blk_sum[256];
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bin = 2047 - (tid * 8 + i);
        const uint32_t c = hist_row[bin];
        s_hist[bin] = c;
        local_sum += c;
    }
    s_blk_sum[tid] = local_sum;
    __syncthreads();

    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_tie_budget;
    if (tid == 0) {
        uint32_t cum = 0u;
        int tb = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_blk_sum[g];
            if (cum + gs >= static_cast<uint32_t>(kNcDsaTopK)) {
                for (int i = 0; i < 8; ++i) {
                    const int bin = 2047 - (g * 8 + i);
                    const uint32_t c = s_hist[bin];
                    if (cum + c >= static_cast<uint32_t>(kNcDsaTopK)) {
                        tb = bin;
                        break;
                    }
                    cum += c;
                }
                break;
            }
            cum += gs;
        }
        s_thresh_bin = static_cast<uint32_t>(tb);
        s_tie_budget = static_cast<uint32_t>(kNcDsaTopK) - cum;
    }
    __syncthreads();

    const uint32_t tb = s_thresh_bin;
    const float* score_row = scores + static_cast<size_t>(b) * score_stride;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool aligned16 = (reinterpret_cast<unsigned long long>(score_row) & 15ULL) == 0ULL;
    const float4* s4 = reinterpret_cast<const float4*>(score_row);

    uint32_t base_strict = 0u;
    uint32_t base_tie = static_cast<uint32_t>(kNcDsaTopK) - s_tie_budget;
    const int n_tiles = (seq_len + 1023) >> 10;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = (tile << 10) + (tid << 2);
        uint32_t smask = 0u;
        uint32_t tmask = 0u;
        if (aligned16 && t0 + 4 <= seq_len) {
            const float4 v = s4[t0 >> 2];
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bin = nc_float_to_sortable_u32(vals[j]) >> 21;
                if (bin > tb) {
                    smask |= (1u << j);
                } else if (bin == tb) {
                    tmask |= (1u << j);
                }
            }
        } else if (t0 < seq_len) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (t0 + j < seq_len) {
                    const uint32_t bin = nc_float_to_sortable_u32(score_row[t0 + j]) >> 21;
                    if (bin > tb) {
                        smask |= (1u << j);
                    } else if (bin == tb) {
                        tmask |= (1u << j);
                    }
                }
            }
        }
        const uint32_t sc = static_cast<uint32_t>(__popc(smask));
        const uint32_t tc = static_cast<uint32_t>(__popc(tmask));
        uint32_t sw = sc;
        uint32_t tw = tc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t us = __shfl_up_sync(0xFFFFFFFFu, sw, off);
            const uint32_t ut = __shfl_up_sync(0xFFFFFFFFu, tw, off);
            if (lane >= off) {
                sw += us;
                tw += ut;
            }
        }
        const uint32_t s_excl_warp = sw - sc;
        const uint32_t t_excl_warp = tw - tc;
        const int db_off = (tile & 1) << 4;
        if (lane == 31) {
            s_blk_sum[db_off + warp] = sw;
            s_blk_sum[db_off + 8 + warp] = tw;
        }
        __syncthreads();

        uint32_t s_warp_base = base_strict;
        uint32_t t_warp_base = base_tie;
        uint32_t s_tile_tot = 0u;
        uint32_t t_tile_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t ws = s_blk_sum[db_off + w];
            const uint32_t wt = s_blk_sum[db_off + 8 + w];
            if (w < warp) {
                s_warp_base += ws;
                t_warp_base += wt;
            }
            s_tile_tot += ws;
            t_tile_tot += wt;
        }
        if ((smask | tmask) != 0u) {
            uint32_t sp = s_warp_base + s_excl_warp;
            uint32_t tp = t_warp_base + t_excl_warp;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (smask & (1u << j)) {
                    if (sp < static_cast<uint32_t>(kNcDsaTopK)) out_row[sp] = t0 + j;
                    ++sp;
                } else if (tmask & (1u << j)) {
                    if (tp < static_cast<uint32_t>(kNcDsaTopK)) out_row[tp] = t0 + j;
                    ++tp;
                }
            }
        }
        base_strict += s_tile_tot;
        base_tie += t_tile_tot;
    }
}
