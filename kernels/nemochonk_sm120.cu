// LeanSonic — Mistral 5 / NemoChonk-Nano-95B-A7B-Preview Blackwell (`sm_120a`) Kernels (Clean-Room)
// Governed by `spec/LeanSonic/Proofs/NemoChonk.lean`:
//   - 40 hybrid mixer blocks (32 GDP `r=3` Householder + 8 DSA NoPE MQA `topk=2048`)
//   - 32 FFN sublayers (4 Dense + 28 Shortcut Latent MoE `512` experts, `top-10`, `routed_scale=3.16`)
//   - Wide Residual (`3` streams, `max_forget = 0.1`)
//   - Algebraic Half-Rate NVFP4 MoE (`E2M1` + 1 `UE4M3` / 32 elements + per-expert `scale2 = 2^(e_max - 135)`)
//   - Clamped Squared-ReLU: `relu(bf16(16 * tanh(x / 16)))^2`
//   - All `__global__` entrypoints prefixed `nc_` (`ChangeImpactAndNonInterference.lean`).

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

static constexpr int kNcDim             = 3072;
static constexpr int kNcGdpHeads        = 24;
static constexpr int kNcGdpDk           = 128;
static constexpr int kNcGdpDv           = 64;
static constexpr int kNcGdpR            = 3;
static constexpr int kNcGdpConvCh       = 16896; // 3072 + 9216 + 4608
static constexpr int kNcGdpVDim         = 1536;  // 24 * 64
static constexpr int kNcGdpInRows       = 18528; // 16896 + 1536 + 72 + 24
static constexpr int kNcDsaHeads        = 16;
static constexpr int kNcDsaHeadDim      = 256;
static constexpr int kNcDsaIdxHeads     = 4;
static constexpr int kNcDsaIdxDim       = 128;
static constexpr int kNcDsaTopK         = 2048;
static constexpr int kNcMoeExperts      = 512;
static constexpr int kNcMoeTopK         = 10;
static constexpr int kNcMoeLatentDim    = 768;
static constexpr int kNcMoeHiddenDim    = 4096;
static constexpr float kNcMoeScale      = 3.16f;
static constexpr float kNcGdpQScale     = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float kNcDsaAttnScale  = 0.0625f;              // 1 / sqrt(256)
static constexpr float kNcIdxWScale     = 0.04419417382415922f; // 1 / sqrt(128 * 4)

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
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    const float mean = nc_warp_sum(tot) * (1.0f / 3072.0f);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        const float d = vals[i] - mean;
        vals[i] = d;
        sq = fmaf(d, d, sq);
    }
    sq = nc_warp_sum(sq);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    float tot_sq = (lane < 8) ? sm[lane] : 0.0f;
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
    const uint64_t tid = static_cast<uint64_t>(tok_ids[b]);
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
constexpr int kNcGdpReplayHeadFloats = 580;
constexpr int kNcGdpReplayLayerFloats = kNcGdpHeads * kNcGdpReplayHeadFloats; // 13,920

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
