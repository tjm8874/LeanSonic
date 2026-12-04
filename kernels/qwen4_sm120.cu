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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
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

// Generic FLIST 128-element group decoder + s32 dp4a dot product (supports half_bpw in 4..=16).
// Bit-exact 0-ULP match with CPU `decode_flist_group128_i8`.
__device__ __forceinline__ int32_t q4_flist_dp4a_group128(
    const uint32_t* __restrict__ grp_codes,
    const int32_t* __restrict__ sx_q_grp,
    const uint8_t* __restrict__ s_lut_u8,
    int32_t half_bpw) {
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
    float* __restrict__ hc_state,          // [4, 2048]
    const float* __restrict__ branch,      // [2048] or nullptr
    const float* __restrict__ inj_weights, // [4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [4, 2048]
    int zero_centered) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float w_inj = (branch && inj_weights) ? (2.0f * sigmoid_f32(inj_weights[s] * 0.25f)) : 0.0f;
    float* st = hc_state + s * kQ4D;
    float* dst = hc_normed + s * kQ4D;
    const uint16_t* gm = gamma + s * kQ4D;

    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float v = st[d];
        if (branch) {
            v = fmaf(w_inj, branch[d], v);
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
    if (tid == 0) s_inv = rsqrtf(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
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
    const float* __restrict__ hc_normed,   // [4, 2048]
    const float* __restrict__ up_sig,      // [4, 2048] (already sigmoid)
    float* __restrict__ out) {             // [2048]
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kQ4D) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        acc = fmaf(up_sig[s * kQ4D + d], hc_normed[s * kQ4D + d], acc);
    }
    out[d] = acc * 0.25f;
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
        inv_k = rsqrtf(tk * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
        inv_q = rsqrtf(tq * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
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
        const float raw = td * rsqrtf(static_cast<float>(kQ4D));
        const float signed_sqrt = copysignf(sqrtf(fabsf(raw) + 1e-6f), raw);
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
        inv_c = rsqrtf(tc * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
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
        const float inv_q = rsqrtf(q_tot + 1e-6f) * 0.08838834764831845f; // * 1/sqrt(128)
        const float inv_k = rsqrtf(k_tot + 1e-6f);
        sq[tid] *= inv_q;
        sk[tid] *= inv_k;
    }
    __syncthreads();

    const float g_decay = __expf(-__expf(bf16_to_f32(a_log[hv])) * softplus_f32(a_in[hv] + bf16_to_f32(dt_bias[hv])));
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
        const float o_inv = rsqrtf((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
        const float gw = bf16_to_f32(norm_w[tid]);
        out_4096[hv * 128 + tid] = (s_out[tid] * o_inv * gw) * sigmoid_f32(z_in[hv * 128 + tid]);
    }
}

// 7. Full-Attention QSA: Q/K RMSNorm + Partial RoPE (64 dims) + KV Cache Write (FP16 or INT8).
// Grid: `(18, 1)` (16 Q-heads + 2 KV-heads), Block: `256`.
extern "C" __global__ void q4_qsa_norm_rope_kv_write(
    const float* __restrict__ q_proj_8192, // [16, 512] interleaved (256 Q + 256 gate)
    const float* __restrict__ k_proj_512,  // [2, 256]
    const float* __restrict__ v_proj_512,  // [2, 256]
    const uint16_t* __restrict__ q_norm_w, // [256] BF16
    const uint16_t* __restrict__ k_norm_w, // [256] BF16
    const float* __restrict__ inv_freq32,  // [32]
    float* __restrict__ q_out_4096,        // [16, 256]
    float* __restrict__ q_gate_4096,       // [16, 256]
    void* __restrict__ k_cache,            // [cap, 2, 256] fp16 or int8
    void* __restrict__ v_cache,            // [cap, 2, 256] fp16 or int8
    uint16_t* __restrict__ k_scales,         // [cap, 2] or nullptr (FP16 mode)
    uint16_t* __restrict__ v_scales,         // [cap, 2] or nullptr
    const int* __restrict__ step_meta,       // step_meta[1] = pos
    int kv_int8,
    int zero_centered) {
    const int pos = step_meta[1];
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
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(q_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = qv * inv * gw;
        __syncthreads();
        float out = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            __sincosf(ang, &s, &c);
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
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(k_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = kv * inv * gw;
        __syncthreads();
        float k_rot = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            __sincosf(ang, &s, &c);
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
            const float ks = kmax / 127.0f;
            const float vs = vmax / 127.0f;
            if (d == 0) {
                k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
            }
            reinterpret_cast<int8_t*>(k_cache)[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot / ks, -127.0f), 127.0f)));
            reinterpret_cast<int8_t*>(v_cache)[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));
        }
    }
}

// 8a. Flash-Decoding Split-KV Full-Attention Decode (GQA 8Q:1KV warp-per-head, 0 per-token syncthreads!).
// Grid: `(2, 32)` (2 KV heads x 32 KV splits = 64 CTAs), Block: `256` (8 warps = 8 Q-heads sharing 1 KV head).
constexpr int kQ4QsaSplits = 32;
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_decode(
    const float* __restrict__ q_4096,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ split_out,           // [32, 16, 256]
    float* __restrict__ split_ml,            // [32, 16, 2] -> (m, l)
    const int* __restrict__ step_meta,       // seq_len = step_meta[1] + 1
    int kv_int8) {
    const int seq_len = step_meta[1] + 1;
    const int hkv = blockIdx.x;              // 0..1
    const int sp = blockIdx.y;               // 0..31
    const int tid = threadIdx.x;
    const int warp = tid >> 5;               // 0..7 -> Q-head within KV group
    const int lane = tid & 31;               // 0..31 -> 8 dims/lane (32*8 = 256)
    const int hq = hkv * 8 + warp;

    const int chunk = (seq_len + kQ4QsaSplits - 1) / kQ4QsaSplits;
    const int t_beg = sp * chunk;
    const int t_end = (t_beg + chunk < seq_len) ? (t_beg + chunk) : seq_len;

    if (t_beg >= t_end) {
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

    // Cooperatively load K/V into SMEM (256 floats each = 2 KiB) so all 8 Q-heads share 1 KV load!
    __shared__ float sK[256], sV[256];

    for (int t = t_beg; t < t_end; ++t) {
        const size_t off = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 256 + tid;
        if (!kv_int8) {
            sK[tid] = f16_to_f32(reinterpret_cast<const uint16_t*>(k_cache)[off]);
            sV[tid] = f16_to_f32(reinterpret_cast<const uint16_t*>(v_cache)[off]);
        } else {
            const float ks = f16_to_f32(k_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            const float vs = f16_to_f32(v_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
            sK[tid] = static_cast<float>(reinterpret_cast<const int8_t*>(k_cache)[off]) * ks;
            sV[tid] = static_cast<float>(reinterpret_cast<const int8_t*>(v_cache)[off]) * vs;
        }
        __syncthreads();

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], sK[lane * 8 + i], dot);
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m, score);
        const float exp_old = __expf(m - m_new);
        const float exp_cur = __expf(score - m_new);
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

// 8b. Flash-Decoding Split-KV Merge + Q-Gate Multiply. Grid: `(16, 1)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 4) q4_qsa_attn_reduce(
    const float* __restrict__ split_out,     // [32, 16, 256]
    const float* __restrict__ split_ml,      // [32, 16, 2]
    const float* __restrict__ q_gate_4096,   // [16, 256]
    float* __restrict__ out_4096) {          // [16, 256]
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
            const float w = __expf(split_ml[(sp * kQ4QsaNQ + hq) * 2 + 0] - m_max);
            acc = fmaf(w, split_out[(static_cast<size_t>(sp) * kQ4QsaNQ + hq) * 256 + d], acc);
            l_tot = fmaf(w, l, l_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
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
    float p = __expf(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    p /= sum;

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
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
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
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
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
    __shared__ uint8_t s_lut[256];
    __shared__ int32_t sx_q[16 * 32];
    __shared__ float sx_sc[16];
    s_lut[threadIdx.x] = lut256[threadIdx.x];
    sx_q[threadIdx.x] = x_q[threadIdx.x];
    sx_q[threadIdx.x + 256] = x_q[threadIdx.x + 256];
    if (threadIdx.x < 16) sx_sc[threadIdx.x] = x_sc[threadIdx.x];
    __syncthreads();

    const int k = blockIdx.y;
    const int exp = top8_ids[k];
    const int half_bpw = static_cast<int>(half_bpws[exp]);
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
    const int32_t dg = q4_flist_dp4a_group128(cg, sx_q + g * 32, s_lut, half_bpw);
    const int32_t du = q4_flist_dp4a_group128(cu, sx_q + g * 32, s_lut, half_bpw);

    const float qg = static_cast<float>(w13_u8_scales[(static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g]);
    const float qu = static_cast<float>(w13_u8_scales[(static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g]);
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

// 11c. Native FLIST v2 (`8.0 / 5.0 / 3.5 bpw`, VRAM or HostPinned) Top-8 MoE Down + Reduce + Shared.
// 4 groups (`512/128`), 64 rows/CTA (256 threads), Grid: `(32, 1)` (32 × 64 = 2048 rows).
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
    __shared__ uint8_t s_lut[256];
    __shared__ int32_t sx_q[8 * 4 * 32];
    __shared__ float sx_sc[8 * 4];
    s_lut[threadIdx.x] = lut256[threadIdx.x];
    for (int i = threadIdx.x; i < 8 * 4 * 32; i += 256) sx_q[i] = mid_q[i];
    if (threadIdx.x < 32) sx_sc[threadIdx.x] = mid_sc[threadIdx.x];
    __syncthreads();

    const int row_in_cta = threadIdx.x >> 2; // 0..63
    const int g = threadIdx.x & 3;           // 0..3 (4 groups = 512 cols)
    const int r = blockIdx.x * 64 + row_in_cta;
    if (r >= kQ4D) return;

    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        const int half_bpw = static_cast<int>(half_bpws[exp]);
        const size_t exp_word_base = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t grp_words = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* cw = w2_codes + exp_word_base + (static_cast<size_t>(r) * 4u + g) * grp_words;
        const int32_t dot = q4_flist_dp4a_group128(cw, sx_q + (k * 4 + g) * 32, s_lut, half_bpw);
        const float q8 = static_cast<float>(w2_u8_scales[(static_cast<size_t>(exp) * kQ4D + r) * 4u + g]);
        float a = static_cast<float>(dot) * q8 * sx_sc[k * 4 + g];
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (g == 0) {
            a *= w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];
            total = fmaf(top8_weights[k], a, total);
        }
    }
    if (g == 0) {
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

// 13. Deterministic argmax over `logits[248,320]`.
// Grid: `(1, 1)`, Block: `256`.
extern "C" __global__ void q4_argmax_vocab(
    const float* __restrict__ logits,
    int* __restrict__ out_id) {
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
        out_id[0] = bi;
    }
}

// 14. On-the-fly Q8 Symmetric Per-Row GEMV (16 GB Zero-Spill Dense Mode, `-2.14 GiB` VRAM).
// Grid: `(ceil(rows / 8), 1)`, Block: `256` (8 warps = 8 output rows/CTA).
extern "C" __global__ void __launch_bounds__(256, 4) q4_q8_gemv(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int post_op) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r) * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n16 = cols >> 4;
    float acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        const uint4 wv = w4[i];
        const float4 xv0 = x4[i * 4 + 0];
        const float4 xv1 = x4[i * 4 + 1];
        const float4 xv2 = x4[i * 4 + 2];
        const float4 xv3 = x4[i * 4 + 3];
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >>  0) & 0xFFu)), xv0.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >>  8) & 0xFFu)), xv0.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >> 16) & 0xFFu)), xv0.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.x >> 24) & 0xFFu)), xv0.w, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >>  0) & 0xFFu)), xv1.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >>  8) & 0xFFu)), xv1.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >> 16) & 0xFFu)), xv1.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.y >> 24) & 0xFFu)), xv1.w, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >>  0) & 0xFFu)), xv2.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >>  8) & 0xFFu)), xv2.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >> 16) & 0xFFu)), xv2.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.z >> 24) & 0xFFu)), xv2.w, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >>  0) & 0xFFu)), xv3.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >>  8) & 0xFFu)), xv3.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >> 16) & 0xFFu)), xv3.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((wv.w >> 24) & 0xFFu)), xv3.w, acc);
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
        {
            const float4 xv = x4[i * 4 + 0];
            pg = fmaf(fp8_e4m3_to_f32((g.x >>  0) & 0xFFu), xv.x, pg); pu = fmaf(fp8_e4m3_to_f32((u.x >>  0) & 0xFFu), xv.x, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.x >>  8) & 0xFFu), xv.y, pg); pu = fmaf(fp8_e4m3_to_f32((u.x >>  8) & 0xFFu), xv.y, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.x >> 16) & 0xFFu), xv.z, pg); pu = fmaf(fp8_e4m3_to_f32((u.x >> 16) & 0xFFu), xv.z, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.x >> 24) & 0xFFu), xv.w, pg); pu = fmaf(fp8_e4m3_to_f32((u.x >> 24) & 0xFFu), xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 1];
            pg = fmaf(fp8_e4m3_to_f32((g.y >>  0) & 0xFFu), xv.x, pg); pu = fmaf(fp8_e4m3_to_f32((u.y >>  0) & 0xFFu), xv.x, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.y >>  8) & 0xFFu), xv.y, pg); pu = fmaf(fp8_e4m3_to_f32((u.y >>  8) & 0xFFu), xv.y, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.y >> 16) & 0xFFu), xv.z, pg); pu = fmaf(fp8_e4m3_to_f32((u.y >> 16) & 0xFFu), xv.z, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.y >> 24) & 0xFFu), xv.w, pg); pu = fmaf(fp8_e4m3_to_f32((u.y >> 24) & 0xFFu), xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 2];
            pg = fmaf(fp8_e4m3_to_f32((g.z >>  0) & 0xFFu), xv.x, pg); pu = fmaf(fp8_e4m3_to_f32((u.z >>  0) & 0xFFu), xv.x, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.z >>  8) & 0xFFu), xv.y, pg); pu = fmaf(fp8_e4m3_to_f32((u.z >>  8) & 0xFFu), xv.y, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.z >> 16) & 0xFFu), xv.z, pg); pu = fmaf(fp8_e4m3_to_f32((u.z >> 16) & 0xFFu), xv.z, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.z >> 24) & 0xFFu), xv.w, pg); pu = fmaf(fp8_e4m3_to_f32((u.z >> 24) & 0xFFu), xv.w, pu);
        }
        {
            const float4 xv = x4[i * 4 + 3];
            pg = fmaf(fp8_e4m3_to_f32((g.w >>  0) & 0xFFu), xv.x, pg); pu = fmaf(fp8_e4m3_to_f32((u.w >>  0) & 0xFFu), xv.x, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.w >>  8) & 0xFFu), xv.y, pg); pu = fmaf(fp8_e4m3_to_f32((u.w >>  8) & 0xFFu), xv.y, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.w >> 16) & 0xFFu), xv.z, pg); pu = fmaf(fp8_e4m3_to_f32((u.w >> 16) & 0xFFu), xv.z, pu);
            pg = fmaf(fp8_e4m3_to_f32((g.w >> 24) & 0xFFu), xv.w, pg); pu = fmaf(fp8_e4m3_to_f32((u.w >> 24) & 0xFFu), xv.w, pu);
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
        float p = 0.0f;
        p = fmaf(fp8_e4m3_to_f32((wv.x >>  0) & 0xFFu), x0.x, p);
        p = fmaf(fp8_e4m3_to_f32((wv.x >>  8) & 0xFFu), x0.y, p);
        p = fmaf(fp8_e4m3_to_f32((wv.x >> 16) & 0xFFu), x0.z, p);
        p = fmaf(fp8_e4m3_to_f32((wv.x >> 24) & 0xFFu), x0.w, p);
        p = fmaf(fp8_e4m3_to_f32((wv.y >>  0) & 0xFFu), x1.x, p);
        p = fmaf(fp8_e4m3_to_f32((wv.y >>  8) & 0xFFu), x1.y, p);
        p = fmaf(fp8_e4m3_to_f32((wv.y >> 16) & 0xFFu), x1.z, p);
        p = fmaf(fp8_e4m3_to_f32((wv.y >> 24) & 0xFFu), x1.w, p);
        p = fmaf(fp8_e4m3_to_f32((wv.z >>  0) & 0xFFu), x2.x, p);
        p = fmaf(fp8_e4m3_to_f32((wv.z >>  8) & 0xFFu), x2.y, p);
        p = fmaf(fp8_e4m3_to_f32((wv.z >> 16) & 0xFFu), x2.z, p);
        p = fmaf(fp8_e4m3_to_f32((wv.z >> 24) & 0xFFu), x2.w, p);
        p = fmaf(fp8_e4m3_to_f32((wv.w >>  0) & 0xFFu), x3.x, p);
        p = fmaf(fp8_e4m3_to_f32((wv.w >>  8) & 0xFFu), x3.y, p);
        p = fmaf(fp8_e4m3_to_f32((wv.w >> 16) & 0xFFu), x3.z, p);
        p = fmaf(fp8_e4m3_to_f32((wv.w >> 24) & 0xFFu), x3.w, p);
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

// P2b. Batched Tensor Core Q8 Dense GEMM (for 16 GB Q8 Dense mode).
// Grid: `(ceil(N/64), ceil(M/64))`, Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_q8_gemm_tc(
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

    __shared__ uint32_t sA[64][20];
    __shared__ uint32_t sB[64][20];

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int idx = tid + s * 128;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = bm + r;
            const int gn = bn + r;
            const int gk = k0 + c * 2;
            uint32_t av = 0u;
            if (gm < M && gk + 1 < K) {
                const float2 xv = reinterpret_cast<const float2*>(x_f32 + static_cast<size_t>(gm) * K + gk)[0];
                av = q4_pack_bf16x2(xv.x, xv.y);
            }
            sA[r][c] = av;
            uint32_t bv = 0u;
            if (gn < N && gk + 1 < K) {
                const int8_t* wp = w_i8 + static_cast<size_t>(gn) * K + gk;
                bv = q4_pack_bf16x2(static_cast<float>(wp[0]), static_cast<float>(wp[1]));
            }
            sB[r][c] = bv;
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

// P3. Batched 4-Stream HC RMSNorm (+ optional branch residual add). Grid: `(4, B)`, Block: `256`.
extern "C" __global__ void q4_pf_hc_norm4(
    float* __restrict__ hc_state,          // [B, 4, 2048]
    const float* __restrict__ branch,      // [B, 2048] or nullptr
    const float* __restrict__ inj_weights, // [B, 4] or nullptr
    const uint16_t* __restrict__ gamma,    // [4, 2048] BF16
    float* __restrict__ hc_normed,         // [B, 4, 2048]
    int zero_centered) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float w_inj = (branch && inj_weights)
        ? (2.0f * sigmoid_f32(inj_weights[t * 4 + s] * 0.25f)) : 0.0f;
    float* st = hc_state + static_cast<size_t>(t) * kQ4HcD + s * kQ4D;
    float* dst = hc_normed + static_cast<size_t>(t) * kQ4HcD + s * kQ4D;
    const float* br = branch ? (branch + static_cast<size_t>(t) * kQ4D) : nullptr;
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
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
    }
    __syncthreads();
    const float ir = inv_rms;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float g = bf16_to_f32(gm[d]) + (zero_centered ? 1.0f : 0.0f);
        dst[d] = vals[i] * ir * g;
    }
}

// P4. Batched 4-Stream HC Mix: `x_out[t, d] = 0.25 * sum_s sig_up[t, s, d] * hc_normed[t, s, d]`.
// Grid: `(8, B)`, Block: `256`.
extern "C" __global__ void q4_pf_hc_mix4(
    const float* __restrict__ hc_normed,   // [B, 4, 2048]
    const float* __restrict__ mix_up_out,  // [B, 4, 2048]
    const float* __restrict__ block_inj,   // [B, 4] or nullptr
    float* __restrict__ x_out,             // [B, 2048]
    float* __restrict__ inj_out) {         // [B, 4] or nullptr
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= kQ4D) return;
    const float* hn = hc_normed + static_cast<size_t>(t) * kQ4HcD;
    const float* mu = mix_up_out + static_cast<size_t>(t) * kQ4HcD;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        sum = fmaf(mu[s * kQ4D + d], hn[s * kQ4D + d], sum);
    }
    x_out[static_cast<size_t>(t) * kQ4D + d] = sum * 0.25f;
    if (blockIdx.x == 0 && threadIdx.x < 4 && inj_out && block_inj) {
        inj_out[t * 4 + threadIdx.x] = block_inj[t * 4 + threadIdx.x];
    }
}

// P5. Batched Layer-1 PLE/Engram Gate+Conv1d (loops `t = 0..B-1` on-device in 1 launch).
// Grid: `(4, 1)`, Block: `256`.
extern "C" __global__ void q4_pf_ple_gate_conv(
    float* __restrict__ hc_inout,          // [B, 4, 2048]
    const float* __restrict__ key_raw,     // [B, 4, 2048]
    const float* __restrict__ val_raw,     // [B, 2048]
    const uint16_t* __restrict__ norm_k,   // [4, 2048]
    const uint16_t* __restrict__ norm_q,   // [4, 2048]
    const uint16_t* __restrict__ norm_c,   // [4, 2048]
    const uint16_t* __restrict__ conv_w,   // [4, 2048, 4]
    float* __restrict__ conv_hist4,        // [4, 4, 2048]
    int start_pos,
    int B,
    int zero_centered) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int off = s * kQ4D;
    __shared__ float sk[8], sq_s[8], sd[8], sc[8];
    __shared__ float inv_k, inv_q, gate_s, inv_c;

    for (int t = 0; t < B; ++t) {
        const int step_idx = start_pos + t;
        float* hc_t = hc_inout + static_cast<size_t>(t) * kQ4HcD + off;
        const float* kr_t = key_raw + static_cast<size_t>(t) * kQ4HcD + off;
        const float* vr_t = val_raw + static_cast<size_t>(t) * kQ4D;

        float k_v[8], q_v[8];
        float k_sq = 0.0f, q_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = tid + i * 256;
            k_v[i] = kr_t[d];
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
            inv_k = rsqrtf(tk * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
            inv_q = rsqrtf(tq * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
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
            const float raw = td * rsqrtf(static_cast<float>(kQ4D));
            gate_s = sigmoid_f32(copysignf(sqrtf(fabsf(raw) + 1e-6f), raw));
        }
        __syncthreads();

        const float g_val = gate_s;
        const int slot_cur = step_idx & 3;
        float gated[8];
        float c_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = tid + i * 256;
            const float gv = g_val * vr_t[d];
            gated[i] = gv;
            conv_hist4[static_cast<size_t>(slot_cur) * kQ4HcD + off + d] = gv;
            c_sq = fmaf(gv, gv, c_sq);
        }
        c_sq = warp_sum(c_sq);
        if ((tid & 31) == 0) sc[tid >> 5] = c_sq;
        __syncthreads();
        if (tid == 0) {
            float tc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tc += sc[i];
            inv_c = rsqrtf(tc * (1.0f / static_cast<float>(kQ4D)) + 1e-6f);
        }
        __syncthreads();

        const float ic = inv_c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = tid + i * 256;
            const int ch = off + d;
            float conv_acc = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                const int src_step = step_idx - (3 - tap);
                if (src_step >= 0) {
                    const float hv = conv_hist4[static_cast<size_t>(src_step & 3) * kQ4HcD + ch];
                    const float nc = bf16_to_f32(norm_c[ch]) + (zero_centered ? 1.0f : 0.0f);
                    conv_acc = fmaf(hv * ic * nc, bf16_to_f32(conv_w[ch * 4 + tap]), conv_acc);
                }
            }
            hc_t[d] = q_v[i] + gated[i] + silu_f32(conv_acc);
        }
        __syncthreads();
    }
}

// P6a. Batched GDN Causal Conv1d + SiLU + L2 Norm (updates 4-slot conv_state race-free).
// Grid: `(64, 1)` (64 * 128 = 8192 channels, 1 CTA per 128-dim head slice), Block: `128`.
extern "C" __global__ void __launch_bounds__(128, 4) q4_pf_gdn_conv_norm(
    const float* __restrict__ qkv_in,      // [B, 8192]
    const uint16_t* __restrict__ conv_w,   // [8192, 4] BF16
    float* __restrict__ conv_state,        // [4, 8192]
    float* __restrict__ qkv_out,           // [B, 8192] (Q, K L2-normalized; V raw SiLU)
    int start_pos,
    int B) {
    const int blk = blockIdx.x;            // 0..15=Q, 16..31=K, 32..63=V
    const int d = threadIdx.x;             // 0..127
    const int ch = blk * 128 + d;
    const int wb = ch * 4;
    const float w0 = bf16_to_f32(conv_w[wb + 0]);
    const float w1 = bf16_to_f32(conv_w[wb + 1]);
    const float w2 = bf16_to_f32(conv_w[wb + 2]);
    const float w3 = bf16_to_f32(conv_w[wb + 3]);

    float c0 = conv_state[((start_pos + 1) & 3) * 8192 + ch];
    float c1 = conv_state[((start_pos + 2) & 3) * 8192 + ch];
    float c2 = conv_state[((start_pos + 3) & 3) * 8192 + ch];

    __shared__ float s_norm[4];
    const bool is_q = (blk < 16);
    const bool is_k = (blk >= 16 && blk < 32);

    for (int t = 0; t < B; ++t) {
        const float x = qkv_in[static_cast<size_t>(t) * 8192 + ch];
        float v = silu_f32(c0 * w0 + c1 * w1 + c2 * w2 + x * w3);
        c0 = c1; c1 = c2; c2 = x;
        if (is_q || is_k) {
            float n2 = warp_sum(v * v);
            if ((d & 31) == 0) s_norm[d >> 5] = n2;
            __syncthreads();
            const float tot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3];
            float inv = rsqrtf(tot + 1e-6f);
            if (is_q) inv *= 0.08838834764831845f; // * 1/sqrt(128)
            v *= inv;
            __syncthreads();
        }
        qkv_out[static_cast<size_t>(t) * 8192 + ch] = v;
    }

    const int end_pos = start_pos + B;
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

    const float al = __expf(bf16_to_f32(a_log[hv]));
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
        const float g_decay = __expf(-al * softplus_f32(a_in[t * 32 + hv] + dtb));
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
    const float o_inv = rsqrtf((s_onorm[0] + s_onorm[1] + s_onorm[2] + s_onorm[3]) * (1.0f / 128.0f) + 1e-6f);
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
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(q_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = qv * inv * gw;
        __syncthreads();
        float out = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            __sincosf(ang, &s, &c);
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
        const float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        const float gw = bf16_to_f32(k_norm_w[d]) + (zero_centered ? 1.0f : 0.0f);
        s_buf[d] = kv * inv * gw;
        __syncthreads();
        float k_rot = s_buf[d];
        if (d < kQ4RopeD) {
            const int pair = d & 31;
            const float ang = static_cast<float>(pos) * inv_freq32[pair];
            float c, s;
            __sincosf(ang, &s, &c);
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
            const float ks = kmax / 127.0f, vs = vmax / 127.0f;
            if (d == 0) {
                k_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(ks);
                v_scales[static_cast<size_t>(pos) * kQ4QsaNKV + hkv] = f32_to_f16(vs);
            }
            reinterpret_cast<int8_t*>(k_cache)[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(k_rot / ks, -127.0f), 127.0f)));
            reinterpret_cast<int8_t*>(v_cache)[dst_off] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));
        }
    }
}

// P8. GQA 8Q:1KV Shared-KV Causal FlashAttention Prefill (8x less KV reads, 16-token KV SMEM tile!).
// Grid: `(2, B)` (2 KV heads x B query tokens), Block: `256` (8 warps = 8 Q-heads sharing 1 KV head).
extern "C" __global__ void __launch_bounds__(256, 2) q4_pf_qsa_flash_attn(
    const float* __restrict__ q_in,        // [B, 4096]
    const float* __restrict__ q_gate,      // [B, 4096]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const uint16_t* __restrict__ k_scales,
    const uint16_t* __restrict__ v_scales,
    float* __restrict__ out,               // [B, 4096]
    int start_pos,
    int kv_int8) {
    const int hkv = blockIdx.x;            // 0..1
    const int bt = blockIdx.y;
    const int seq_len = start_pos + bt + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;             // 0..31 -> 8 dims/lane
    const int hq = hkv * 8 + warp;

    float qv[8], acc[8];
    const float* q_ptr = q_in + static_cast<size_t>(bt) * 4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = q_ptr[lane * 8 + i];
        acc[i] = 0.0f;
    }

    float m = -__int_as_float(0x7f800000);
    float l = 0.0f;
    const float scale = 0.0625f;

    // 16 KV tokens x 256 FP16 = 8 KiB each (16 KiB total SMEM, 1 syncthreads per 16 KV tokens!)
    __shared__ uint16_t sK[16][256];
    __shared__ uint16_t sV[16][256];

    for (int t0 = 0; t0 < seq_len; t0 += 16) {
        const int cnt = (seq_len - t0 < 16) ? (seq_len - t0) : 16;
        for (int j = 0; j < cnt; ++j) {
            const int t = t0 + j;
            const size_t off = (static_cast<size_t>(t) * kQ4QsaNKV + hkv) * 256 + tid;
            if (!kv_int8) {
                sK[j][tid] = reinterpret_cast<const uint16_t*>(k_cache)[off];
                sV[j][tid] = reinterpret_cast<const uint16_t*>(v_cache)[off];
            } else {
                const float ks = f16_to_f32(k_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
                const float vs = f16_to_f32(v_scales[static_cast<size_t>(t) * kQ4QsaNKV + hkv]);
                sK[j][tid] = f32_to_f16(static_cast<float>(reinterpret_cast<const int8_t*>(k_cache)[off]) * ks);
                sV[j][tid] = f32_to_f16(static_cast<float>(reinterpret_cast<const int8_t*>(v_cache)[off]) * vs);
            }
        }
        __syncthreads();

        for (int j = 0; j < cnt; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], f16_to_f32(sK[j][lane * 8 + i]), dot);
            const float score = warp_sum(dot) * scale;
            const float m_new = fmaxf(m, score);
            const float exp_old = __expf(m - m_new);
            const float exp_cur = __expf(score - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(acc[i], exp_old, exp_cur * f16_to_f32(sV[j][lane * 8 + i]));
            }
            l = fmaf(l, exp_old, exp_cur);
            m = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* g_ptr = q_gate + static_cast<size_t>(bt) * 4096 + hq * 256;
    float* o_ptr = out + static_cast<size_t>(bt) * 4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o_ptr[lane * 8 + i] = (acc[i] * inv_l) * g_ptr[lane * 8 + i];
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

    float p = __expf(v - mx);
    float ws = warp_sum(p);
    if (lane == 0) s_ws[warp] = ws;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_ws[i];
    p /= sum;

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
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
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

// P12.0. On-device 0-sync MoE Expert Histogram + Exclusive Prefix Sum + Scatter (`B <= 1024`).
// Grid: `(1, 1)`, Block: `256` (1 thread per expert `e in 0..255`). Eliminates 40 CPU-GPU syncs/chunk!
extern "C" __global__ void q4_pf_moe_group_sort(
    const int* __restrict__ top8_ids,      // [B * 8]
    int* __restrict__ exp_offsets,         // [257]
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

    // Exclusive prefix sum over 256 counts (8 warps x 32 lanes)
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

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = top8_ids[i];
        if (e >= 0 && e < 256) {
            const int pos = atomicAdd(&s_off[e], 1);
            exp_tok_idx[pos] = i >> 3;
            exp_slot_idx[pos] = i & 7;
        }
    }
}

// P12a. Tensor Core Grouped Official FP8 MoE Up+Gate+SwiGLU (v2.5.1 BM=32, BN=64, BK=32, 256 threads).
// Grid: `(8, 256)` (8 * 64 = 512 rows x 256 experts), Block: `256` (8 warps: 2 M-warps x 4 N-warps).
// 2x token reuse per FP8 weight load + parallel gate/up unpack (threads 0..127 gate, 128..255 up).
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_fp8_up_grouped(
    const uint8_t* __restrict__ gate_up_fp8,
    const float* __restrict__ gate_up_sc,
    const float* __restrict__ x_f32,       // [B, 2048]
    const int* __restrict__ exp_offsets,   // [257]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ mid_out) {         // [B, 8, 512]
    const int exp = blockIdx.y;
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (beg >= end) return;

    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;             // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;       // 0 or 16
    const int wn = (warp & 3) * 16;        // 0, 16, 32, 48
    const int gid = lane >> 2;             // 0..7
    const int tid4 = lane & 3;             // 0..3

    __shared__ uint32_t sA[32][20];        // 32 tokens x 32 bf16
    __shared__ uint32_t sBg[64][20];       // 64 rows x 32 bf16 (gate)
    __shared__ uint32_t sBu[64][20];       // 64 rows x 32 bf16 (up)
    __shared__ uint32_t s_lo[256];         // Unscaled E4M3 -> BF16 low 16-bit LUT (zero FMUL/CVT!)
    __shared__ uint32_t s_hi[256];         // Unscaled E4M3 -> BF16 high 16-bit LUT
    __shared__ int s_tok[32], s_slot[32];

    {
        const float fv = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
        const uint32_t b16 = q4_pack_bf16x2(fv, 0.0f) & 0xFFFFu;
        s_lo[tid] = b16;
        s_hi[tid] = b16 << 16;
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(exp) * (2 * kQ4MoeFf) * kQ4D;
    const uint8_t* exp_fp8 = gate_up_fp8 + base;
    const float* exp_sc = gate_up_sc + static_cast<size_t>(exp) * 8u * 16u;
    const int n_blk = bn >> 7;             // Constant for all 64 rows in CTA!

    const int half_tid = tid & 127;
    const int is_up = tid >> 7;            // 0 = gate (threads 0..127), 1 = up (threads 128..255)
    const int wr = half_tid >> 1;          // 0..63
    const int wc = (half_tid & 1) * 16;    // 0 or 16
    const int wsc_base = (half_tid & 1) * 8;
    const int gr = bn + wr;

    // Activation load mapping: 32 rows x 8 float4 = 256 float4 -> 1 float4 per thread!
    const int a_tm = tid >> 3;             // 0..31
    const int a_c4 = tid & 7;              // 0..7

    for (int p0 = beg; p0 < end; p0 += 32) {
        const int cnt = (end - p0 < 32) ? (end - p0) : 32;
        if (tid < 32) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        float acc_u[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        const int my_tok = s_tok[a_tm];
        const bool a_valid = (a_tm < cnt);

        // Outer loop over 128-element scale blocks (`cb = 0..15`), inner loop 4 x BK=32!
        for (int cb = 0; cb < 16; ++cb) {
            float bg[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            float bu[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k0 = cb * 128 + kb * 32;
                uint32_t av0 = 0u, av1 = 0u;
                if (a_valid) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(my_tok) * kQ4D + k0 + a_c4 * 4)[0];
                    av0 = q4_pack_bf16x2(xv.x, xv.y);
                    av1 = q4_pack_bf16x2(xv.z, xv.w);
                }
                sA[a_tm][a_c4 * 2 + 0] = av0;
                sA[a_tm][a_c4 * 2 + 1] = av1;

                const size_t w_row = static_cast<size_t>(is_up ? (kQ4MoeFf + gr) : gr);
                const uint4 wv = reinterpret_cast<const uint4*>(exp_fp8 + w_row * kQ4D + k0 + wc)[0];
                uint32_t* dstB = is_up ? &sBu[wr][wsc_base] : &sBg[wr][wsc_base];
                dstB[0] = s_lo[(wv.x >>  0) & 0xFFu] | s_hi[(wv.x >>  8) & 0xFFu];
                dstB[1] = s_lo[(wv.x >> 16) & 0xFFu] | s_hi[(wv.x >> 24) & 0xFFu];
                dstB[2] = s_lo[(wv.y >>  0) & 0xFFu] | s_hi[(wv.y >>  8) & 0xFFu];
                dstB[3] = s_lo[(wv.y >> 16) & 0xFFu] | s_hi[(wv.y >> 24) & 0xFFu];
                dstB[4] = s_lo[(wv.z >>  0) & 0xFFu] | s_hi[(wv.z >>  8) & 0xFFu];
                dstB[5] = s_lo[(wv.z >> 16) & 0xFFu] | s_hi[(wv.z >> 24) & 0xFFu];
                dstB[6] = s_lo[(wv.w >>  0) & 0xFFu] | s_hi[(wv.w >>  8) & 0xFFu];
                dstB[7] = s_lo[(wv.w >> 16) & 0xFFu] | s_hi[(wv.w >> 24) & 0xFFu];
                __syncthreads();

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ko = kk * 8;
                    const uint32_t a0 = sA[wm + gid][ko + tid4];
                    const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                    const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                    const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                    #pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        const int rn = wn + in * 8;
                        q4_mma_m16n8k16_bf16(
                            bg[in][0], bg[in][1], bg[in][2], bg[in][3],
                            a0, a1, a2, a3, sBg[rn + gid][ko + tid4], sBg[rn + gid][ko + tid4 + 4]);
                        q4_mma_m16n8k16_bf16(
                            bu[in][0], bu[in][1], bu[in][2], bu[in][3],
                            a0, a1, a2, a3, sBu[rn + gid][ko + tid4], sBu[rn + gid][ko + tid4 + 4]);
                    }
                }
                __syncthreads();
            }
            const float sg = exp_sc[n_blk * 16 + cb];
            const float su = exp_sc[(4 + n_blk) * 16 + cb];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc_g[in][r] = fmaf(bg[in][r], sg, acc_g[in][r]);
                    acc_u[in][r] = fmaf(bu[in][r], su, acc_u[in][r]);
                }
            }
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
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

// P12b. Tensor Core Grouped Official FP8 MoE Down (v2.5.1 BM=32, BN=64, BK=32, 256 threads).
// Grid: `(32, 256)` (32 * 64 = 2048 rows x 256 experts), Block: `256` (8 warps: 2 M-warps x 4 N-warps).
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_fp8_down_grouped(
    const uint8_t* __restrict__ down_fp8,
    const float* __restrict__ down_sc,
    const float* __restrict__ mid_in,      // [B, 8, 512]
    const float* __restrict__ top8_w,      // [B, 8]
    const int* __restrict__ exp_offsets,   // [257]
    const int* __restrict__ exp_tok_idx,   // [B * 8]
    const int* __restrict__ exp_slot_idx,  // [B * 8]
    float* __restrict__ branch_out) {      // [B, 8, 2048]
    const int exp = blockIdx.y;
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (beg >= end) return;

    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[32][20];
    __shared__ uint32_t sB[64][20];
    __shared__ uint32_t s_lo[256];
    __shared__ uint32_t s_hi[256];
    __shared__ int s_tok[32], s_slot[32];
    __shared__ float s_w[32];

    {
        const float fv = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
        const uint32_t b16 = q4_pack_bf16x2(fv, 0.0f) & 0xFFFFu;
        s_lo[tid] = b16;
        s_hi[tid] = b16 << 16;
    }
    __syncthreads();

    const uint8_t* exp_fp8 = down_fp8 + static_cast<size_t>(exp) * kQ4D * kQ4MoeFf;
    const float* exp_sc = down_sc + static_cast<size_t>(exp) * 16u * 4u;
    const int n_blk = bn >> 7;

    const int a_tm = tid >> 3;
    const int a_c4 = tid & 7;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const int cnt = (end - p0 < 32) ? (end - p0) : 32;
        if (tid < 32) {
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

        float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        const size_t my_mid_base = (static_cast<size_t>(s_tok[a_tm]) * kQ4TopK + s_slot[a_tm]) * kQ4MoeFf;
        const bool a_valid = (a_tm < cnt);

        for (int cb = 0; cb < 4; ++cb) {
            float blk[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k0 = cb * 128 + kb * 32;
                uint32_t av0 = 0u, av1 = 0u;
                if (a_valid) {
                    const float4 xv = reinterpret_cast<const float4*>(mid_in + my_mid_base + k0 + a_c4 * 4)[0];
                    av0 = q4_pack_bf16x2(xv.x, xv.y);
                    av1 = q4_pack_bf16x2(xv.z, xv.w);
                }
                sA[a_tm][a_c4 * 2 + 0] = av0;
                sA[a_tm][a_c4 * 2 + 1] = av1;

                if (tid < 128) {
                    const int wr = tid >> 1;
                    const int wc = (tid & 1) * 16;
                    const int wsc_base = (tid & 1) * 8;
                    const int gr = bn + wr;
                    const uint4 wv = reinterpret_cast<const uint4*>(exp_fp8 + static_cast<size_t>(gr) * kQ4MoeFf + k0 + wc)[0];
                    sB[wr][wsc_base + 0] = s_lo[(wv.x >>  0) & 0xFFu] | s_hi[(wv.x >>  8) & 0xFFu];
                    sB[wr][wsc_base + 1] = s_lo[(wv.x >> 16) & 0xFFu] | s_hi[(wv.x >> 24) & 0xFFu];
                    sB[wr][wsc_base + 2] = s_lo[(wv.y >>  0) & 0xFFu] | s_hi[(wv.y >>  8) & 0xFFu];
                    sB[wr][wsc_base + 3] = s_lo[(wv.y >> 16) & 0xFFu] | s_hi[(wv.y >> 24) & 0xFFu];
                    sB[wr][wsc_base + 4] = s_lo[(wv.z >>  0) & 0xFFu] | s_hi[(wv.z >>  8) & 0xFFu];
                    sB[wr][wsc_base + 5] = s_lo[(wv.z >> 16) & 0xFFu] | s_hi[(wv.z >> 24) & 0xFFu];
                    sB[wr][wsc_base + 6] = s_lo[(wv.w >>  0) & 0xFFu] | s_hi[(wv.w >>  8) & 0xFFu];
                    sB[wr][wsc_base + 7] = s_lo[(wv.w >> 16) & 0xFFu] | s_hi[(wv.w >> 24) & 0xFFu];
                }
                __syncthreads();

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ko = kk * 8;
                    const uint32_t a0 = sA[wm + gid][ko + tid4];
                    const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                    const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                    const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                    #pragma unroll
                    for (int in = 0; in < 2; ++in) {
                        const int rn = wn + in * 8;
                        q4_mma_m16n8k16_bf16(
                            blk[in][0], blk[in][1], blk[in][2], blk[in][3],
                            a0, a1, a2, a3, sB[rn + gid][ko + tid4], sB[rn + gid][ko + tid4 + 4]);
                    }
                }
                __syncthreads();
            }
            const float sc = exp_sc[n_blk * 4 + cb];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[in][r] = fmaf(blk[in][r], sc, acc[in][r]);
                }
            }
        }

        const int m0 = wm + gid;
        const int m1 = wm + gid + 8;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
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
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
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
    s_lut[tid] = lut_u8[tid];
    s_xq[tid] = x_q_i32[static_cast<size_t>(tok) * 512 + tid];
    s_xq[tid + 256] = x_q_i32[static_cast<size_t>(tok) * 512 + tid + 256];
    if (tid < 16) s_xsc[tid] = x_scales[static_cast<size_t>(tok) * 16 + tid];
    __syncthreads();

    const int half_bpw = static_cast<int>(half_bpws[exp]);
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
    const float qg = static_cast<float>(w13_u8_scales[(static_cast<size_t>(exp) * (2 * kQ4MoeFf) + rg) * 16u + g]);
    const float qu = static_cast<float>(w13_u8_scales[(static_cast<size_t>(exp) * (2 * kQ4MoeFf) + ru) * 16u + g]);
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
    s_lut[tid] = lut_u8[tid];
    const size_t base_q = static_cast<size_t>(t) * kQ4TopK * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_mq[i * 256 + tid] = mid_q_i32[base_q + i * 256 + tid];
    if (tid < kQ4TopK * 4) s_msc[tid] = mid_scales[static_cast<size_t>(t) * kQ4TopK * 4 + tid];
    __syncthreads();

    if (r >= kQ4D) return;
    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[t * kQ4TopK + k];
        const int half_bpw = static_cast<int>(half_bpws[exp]);
        const size_t word_off = static_cast<size_t>(w2_offsets[exp]) >> 2;
        const size_t gw = static_cast<size_t>(half_bpw) * 2u;
        const uint32_t* r_codes = w2_codes + word_off + static_cast<size_t>(r) * (4u * gw);
        const size_t g_base = (static_cast<size_t>(exp) * kQ4D + r) * 4u;
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int32_t dot = q4_flist_dp4a_group128(
                r_codes + g * gw, s_mq + k * 128 + g * 32, s_lut, half_bpw);
            const float gsc = static_cast<float>(w2_u8_scales[g_base + g]);
            acc = fmaf(static_cast<float>(dot) * gsc, s_msc[k * 4 + g], acc);
        }
        acc *= w2_row_scales[static_cast<size_t>(exp) * kQ4D + r];
        total = fmaf(top8_w[t * kQ4TopK + k], acc, total);
    }
    const size_t idx = static_cast<size_t>(t) * kQ4D + r;
    branch_out[idx] = fmaf(sigmoid_f32(sh_gate[t]), sh_out[idx], total);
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

// M2. Weight-sharing Q8 GEMV for `C in 1..=4` concurrent slots (16 GB Q8 Dense mode).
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
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;

    const uint2* w2 = reinterpret_cast<const uint2*>(w_i8 + static_cast<size_t>(r) * cols);
    const int n8 = cols >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const float4* x0 = reinterpret_cast<const float4*>(x);
    const float4* x1 = reinterpret_cast<const float4*>(x + (C > 1 ? static_cast<size_t>(cols) : 0u));
    const float4* x2 = reinterpret_cast<const float4*>(x + (C > 2 ? static_cast<size_t>(2) * cols : 0u));
    const float4* x3 = reinterpret_cast<const float4*>(x + (C > 3 ? static_cast<size_t>(3) * cols : 0u));

    for (int i = lane; i < n8; i += 32) {
        const uint2 wv = w2[i];
        const float f0 = static_cast<float>(static_cast<int8_t>((wv.x >>  0) & 0xFFu));
        const float f1 = static_cast<float>(static_cast<int8_t>((wv.x >>  8) & 0xFFu));
        const float f2 = static_cast<float>(static_cast<int8_t>((wv.x >> 16) & 0xFFu));
        const float f3 = static_cast<float>(static_cast<int8_t>((wv.x >> 24) & 0xFFu));
        const float f4 = static_cast<float>(static_cast<int8_t>((wv.y >>  0) & 0xFFu));
        const float f5 = static_cast<float>(static_cast<int8_t>((wv.y >>  8) & 0xFFu));
        const float f6 = static_cast<float>(static_cast<int8_t>((wv.y >> 16) & 0xFFu));
        const float f7 = static_cast<float>(static_cast<int8_t>((wv.y >> 24) & 0xFFu));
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

// F3. Issue #491 Insight B: 8-Column Value-Tile GDN Verify (`B = 1..8`, 0-ULP == q4_gdn_decode_step!).
// Grid: `(32 * 16 = 512, 1)` (32 heads x 16 value tiles of 8 rows), Block: `256` (8 warps = 1 row/warp).
// Saturates all Blackwell SMs (512 CTAs vs 32 CTAs), holds 8x128 state in 4 FP32 regs/thread (STACK: 0).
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

    const float al = bf16_to_f32(a_log[hv]);
    const float db = bf16_to_f32(dt_bias[hv]);

    for (int t = 0; t < B; ++t) {
        const float* base = qkv_norm + static_cast<size_t>(t) * 8192u;
        const float4 qv = reinterpret_cast<const float4*>(base + hk * 128)[lane];
        const float4 kv = reinterpret_cast<const float4*>(base + 2048 + hk * 128)[lane];
        const float v_row = base[4096 + hv * 128 + row];

        const float x_a = a_raw[t * 32 + hv] + db;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(-__expf(al) * sp);
        const float beta = sigmoid_f32(b_raw[t * 32 + hv]);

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
        inv_rms = rsqrtf(tot / static_cast<float>(dim) + 1e-6f);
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
// Phase 5 (v2.5.3): Native ModelOpt NVFP4 (E2M1 + E4M3 block-16 + F32 sc2) MoE
// ============================================================================

__device__ __forceinline__ float nvfp4_e2m1_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    float v;
    if (mag == 0u) v = 0.0f;
    else if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else v = 6.0f;
    return (nib & 8u) ? -v : v;
}

// N1. Decode Top-8 NVFP4 MoE Up + Gate + SwiGLU.
// Each `uint2` (8 bytes) = 16 NVFP4 weights = EXACTLY 1 block-16 FP8 E4M3 scale!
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
    __shared__ float s_e2m1[16];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    if (threadIdx.x < 16) s_e2m1[threadIdx.x] = nvfp4_e2m1_to_f32(static_cast<uint32_t>(threadIdx.x));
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
    // 128 blocks of 16 weights -> 4 iterations per lane (`lane = 0..31`)
    for (int blk = lane; blk < 128; blk += 32) {
        const uint2 gv = wg2[blk];
        const uint2 uv = wu2[blk];
        const float sg = s_e4m3[sg_row[blk]];
        const float su = s_e4m3[su_row[blk]];
        float bg = 0.0f, bu = 0.0f;
        {
            const float4 x0 = x4[blk * 4 + 0];
            bg = fmaf(s_e2m1[(gv.x >>  0) & 0xFu], x0.x, bg); bu = fmaf(s_e2m1[(uv.x >>  0) & 0xFu], x0.x, bu);
            bg = fmaf(s_e2m1[(gv.x >>  4) & 0xFu], x0.y, bg); bu = fmaf(s_e2m1[(uv.x >>  4) & 0xFu], x0.y, bu);
            bg = fmaf(s_e2m1[(gv.x >>  8) & 0xFu], x0.z, bg); bu = fmaf(s_e2m1[(uv.x >>  8) & 0xFu], x0.z, bu);
            bg = fmaf(s_e2m1[(gv.x >> 12) & 0xFu], x0.w, bg); bu = fmaf(s_e2m1[(uv.x >> 12) & 0xFu], x0.w, bu);
        }
        {
            const float4 x1 = x4[blk * 4 + 1];
            bg = fmaf(s_e2m1[(gv.x >> 16) & 0xFu], x1.x, bg); bu = fmaf(s_e2m1[(uv.x >> 16) & 0xFu], x1.x, bu);
            bg = fmaf(s_e2m1[(gv.x >> 20) & 0xFu], x1.y, bg); bu = fmaf(s_e2m1[(uv.x >> 20) & 0xFu], x1.y, bu);
            bg = fmaf(s_e2m1[(gv.x >> 24) & 0xFu], x1.z, bg); bu = fmaf(s_e2m1[(uv.x >> 24) & 0xFu], x1.z, bu);
            bg = fmaf(s_e2m1[(gv.x >> 28) & 0xFu], x1.w, bg); bu = fmaf(s_e2m1[(uv.x >> 28) & 0xFu], x1.w, bu);
        }
        {
            const float4 x2 = x4[blk * 4 + 2];
            bg = fmaf(s_e2m1[(gv.y >>  0) & 0xFu], x2.x, bg); bu = fmaf(s_e2m1[(uv.y >>  0) & 0xFu], x2.x, bu);
            bg = fmaf(s_e2m1[(gv.y >>  4) & 0xFu], x2.y, bg); bu = fmaf(s_e2m1[(uv.y >>  4) & 0xFu], x2.y, bu);
            bg = fmaf(s_e2m1[(gv.y >>  8) & 0xFu], x2.z, bg); bu = fmaf(s_e2m1[(uv.y >>  8) & 0xFu], x2.z, bu);
            bg = fmaf(s_e2m1[(gv.y >> 12) & 0xFu], x2.w, bg); bu = fmaf(s_e2m1[(uv.y >> 12) & 0xFu], x2.w, bu);
        }
        {
            const float4 x3 = x4[blk * 4 + 3];
            bg = fmaf(s_e2m1[(gv.y >> 16) & 0xFu], x3.x, bg); bu = fmaf(s_e2m1[(uv.y >> 16) & 0xFu], x3.x, bu);
            bg = fmaf(s_e2m1[(gv.y >> 20) & 0xFu], x3.y, bg); bu = fmaf(s_e2m1[(uv.y >> 20) & 0xFu], x3.y, bu);
            bg = fmaf(s_e2m1[(gv.y >> 24) & 0xFu], x3.z, bg); bu = fmaf(s_e2m1[(uv.y >> 24) & 0xFu], x3.z, bu);
            bg = fmaf(s_e2m1[(gv.y >> 28) & 0xFu], x3.w, bg); bu = fmaf(s_e2m1[(uv.y >> 28) & 0xFu], x3.w, bu);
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

// N2. Decode Top-8 NVFP4 MoE Down + Weighted Reduce + Shared Expert.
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
    __shared__ float s_e2m1[16];
    s_e4m3[threadIdx.x] = fp8_e4m3_to_f32(static_cast<uint8_t>(threadIdx.x));
    if (threadIdx.x < 16) s_e2m1[threadIdx.x] = nvfp4_e2m1_to_f32(static_cast<uint32_t>(threadIdx.x));
    __syncthreads();

    float total = 0.0f;
    for (int k = 0; k < kQ4TopK; ++k) {
        const int exp = top8_ids[k];
        const float w_k = top8_w[k] * down_sc2[exp];
        const uint2* wd2 = reinterpret_cast<const uint2*>(
            down_u8 + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 2));
        const uint8_t* sd_row = down_sc + (static_cast<size_t>(exp) * kQ4D + r) * (kQ4MoeFf / 16);
        const float4* m4 = reinterpret_cast<const float4*>(mid_in + k * kQ4MoeFf);
        // 32 blocks of 16 weights = EXACTLY 1 block per lane!
        const uint2 dv = wd2[lane];
        const float sd = s_e4m3[sd_row[lane]];
        float bd = 0.0f;
        {
            const float4 m0 = m4[lane * 4 + 0];
            bd = fmaf(s_e2m1[(dv.x >>  0) & 0xFu], m0.x, bd);
            bd = fmaf(s_e2m1[(dv.x >>  4) & 0xFu], m0.y, bd);
            bd = fmaf(s_e2m1[(dv.x >>  8) & 0xFu], m0.z, bd);
            bd = fmaf(s_e2m1[(dv.x >> 12) & 0xFu], m0.w, bd);
        }
        {
            const float4 m1 = m4[lane * 4 + 1];
            bd = fmaf(s_e2m1[(dv.x >> 16) & 0xFu], m1.x, bd);
            bd = fmaf(s_e2m1[(dv.x >> 20) & 0xFu], m1.y, bd);
            bd = fmaf(s_e2m1[(dv.x >> 24) & 0xFu], m1.z, bd);
            bd = fmaf(s_e2m1[(dv.x >> 28) & 0xFu], m1.w, bd);
        }
        {
            const float4 m2 = m4[lane * 4 + 2];
            bd = fmaf(s_e2m1[(dv.y >>  0) & 0xFu], m2.x, bd);
            bd = fmaf(s_e2m1[(dv.y >>  4) & 0xFu], m2.y, bd);
            bd = fmaf(s_e2m1[(dv.y >>  8) & 0xFu], m2.z, bd);
            bd = fmaf(s_e2m1[(dv.y >> 12) & 0xFu], m2.w, bd);
        }
        {
            const float4 m3 = m4[lane * 4 + 3];
            bd = fmaf(s_e2m1[(dv.y >> 16) & 0xFu], m3.x, bd);
            bd = fmaf(s_e2m1[(dv.y >> 20) & 0xFu], m3.y, bd);
            bd = fmaf(s_e2m1[(dv.y >> 24) & 0xFu], m3.z, bd);
            bd = fmaf(s_e2m1[(dv.y >> 28) & 0xFu], m3.w, bd);
        }
        const float dot = warp_sum(bd * sd);
        if (lane == 0) total = fmaf(w_k, dot, total);
    }
    if (lane == 0) {
        branch_out[r] = fmaf(sigmoid_f32(sh_gate[0]), sh_out[r], total);
    }
}

// N3. Batched Tensor Core Grouped NVFP4 MoE Up+Gate+SwiGLU (BM=32, BN=64, BK=32, 256 threads).
// Grid: `(8, 256)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_nvfp4_up_grouped(
    const uint8_t* __restrict__ gate_up_u8,  // [256, 1024, 1024]
    const uint8_t* __restrict__ gate_up_sc,  // [256, 1024, 128] E4M3
    const float* __restrict__ gate_up_sc2,   // [256, 2]
    const float* __restrict__ x_f32,         // [B, 2048]
    const int* __restrict__ exp_offsets,     // [257]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ mid_out) {           // [B, 8, 512]
    const int exp = blockIdx.y;
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (beg >= end) return;

    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[32][20];
    __shared__ uint32_t sBg[64][20];
    __shared__ uint32_t sBu[64][20];
    __shared__ float s_e4m3[256];
    __shared__ float s_e2m1[16];
    __shared__ int s_tok[32], s_slot[32];

    s_e4m3[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    if (tid < 16) s_e2m1[tid] = nvfp4_e2m1_to_f32(static_cast<uint32_t>(tid));
    __syncthreads();

    const uint8_t* exp_w = gate_up_u8 + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 2);
    const uint8_t* exp_s = gate_up_sc + static_cast<size_t>(exp) * (2 * kQ4MoeFf) * (kQ4D / 16);
    const float g_sc2 = gate_up_sc2[exp * 2 + 0];
    const float u_sc2 = gate_up_sc2[exp * 2 + 1];

    // 256 threads: 0..127 load gate (64 rows x 2 blocks of 16), 128..255 load up!
    const int half_tid = tid & 127;
    const int is_up = tid >> 7;
    const int wr = half_tid >> 1;            // 0..63
    const int wblk = half_tid & 1;           // 0 or 1 (16 weights = 8 bytes = uint2)
    const int gr = bn + wr;

    const int a_tm = tid >> 3;
    const int a_c4 = tid & 7;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const int cnt = (end - p0 < 32) ? (end - p0) : 32;
        if (tid < 32) {
            s_tok[tid] = (tid < cnt) ? exp_tok_idx[p0 + tid] : 0;
            s_slot[tid] = (tid < cnt) ? exp_slot_idx[p0 + tid] : 0;
        }
        __syncthreads();

        float acc_g[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        float acc_u[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        const int my_tok = s_tok[a_tm];
        const bool a_valid = (a_tm < cnt);

        for (int k0 = 0; k0 < kQ4D; k0 += 32) {
            uint32_t av0 = 0u, av1 = 0u;
            if (a_valid) {
                const float4 xv = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(my_tok) * kQ4D + k0 + a_c4 * 4)[0];
                av0 = q4_pack_bf16x2(xv.x, xv.y);
                av1 = q4_pack_bf16x2(xv.z, xv.w);
            }
            sA[a_tm][a_c4 * 2 + 0] = av0;
            sA[a_tm][a_c4 * 2 + 1] = av1;

            const size_t w_row = static_cast<size_t>(is_up ? (kQ4MoeFf + gr) : gr);
            const int blk = (k0 >> 4) + wblk;
            const uint2 wv = reinterpret_cast<const uint2*>(exp_w + w_row * (kQ4D / 2) + blk * 8)[0];
            const float sc = s_e4m3[exp_s[w_row * (kQ4D / 16) + blk]];
            uint32_t* dstB = is_up ? &sBu[wr][wblk * 8] : &sBg[wr][wblk * 8];
            dstB[0] = q4_pack_bf16x2(s_e2m1[(wv.x >>  0) & 0xFu] * sc, s_e2m1[(wv.x >>  4) & 0xFu] * sc);
            dstB[1] = q4_pack_bf16x2(s_e2m1[(wv.x >>  8) & 0xFu] * sc, s_e2m1[(wv.x >> 12) & 0xFu] * sc);
            dstB[2] = q4_pack_bf16x2(s_e2m1[(wv.x >> 16) & 0xFu] * sc, s_e2m1[(wv.x >> 20) & 0xFu] * sc);
            dstB[3] = q4_pack_bf16x2(s_e2m1[(wv.x >> 24) & 0xFu] * sc, s_e2m1[(wv.x >> 28) & 0xFu] * sc);
            dstB[4] = q4_pack_bf16x2(s_e2m1[(wv.y >>  0) & 0xFu] * sc, s_e2m1[(wv.y >>  4) & 0xFu] * sc);
            dstB[5] = q4_pack_bf16x2(s_e2m1[(wv.y >>  8) & 0xFu] * sc, s_e2m1[(wv.y >> 12) & 0xFu] * sc);
            dstB[6] = q4_pack_bf16x2(s_e2m1[(wv.y >> 16) & 0xFu] * sc, s_e2m1[(wv.y >> 20) & 0xFu] * sc);
            dstB[7] = q4_pack_bf16x2(s_e2m1[(wv.y >> 24) & 0xFu] * sc, s_e2m1[(wv.y >> 28) & 0xFu] * sc);
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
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
        for (int in = 0; in < 2; ++in) {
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

// N4. Batched Tensor Core Grouped NVFP4 MoE Down -> deterministic `[B, 8, 2048]` (BM=32, BN=64, BK=32).
// Grid: `(32, 256)`, Block: `256`.
extern "C" __global__ void __launch_bounds__(256, 3) q4_pf_moe_nvfp4_down_grouped(
    const uint8_t* __restrict__ down_u8,     // [256, 2048, 256]
    const uint8_t* __restrict__ down_sc,     // [256, 2048, 32] E4M3
    const float* __restrict__ down_sc2,      // [256]
    const float* __restrict__ mid_in,        // [B, 8, 512]
    const float* __restrict__ top8_w,        // [B, 8]
    const int* __restrict__ exp_offsets,     // [257]
    const int* __restrict__ exp_tok_idx,     // [B * 8]
    const int* __restrict__ exp_slot_idx,    // [B * 8]
    float* __restrict__ branch_out) {        // [B, 8, 2048]
    const int exp = blockIdx.y;
    const int beg = exp_offsets[exp];
    const int end = exp_offsets[exp + 1];
    if (beg >= end) return;

    const int bn = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ uint32_t sA[32][20];
    __shared__ uint32_t sB[64][20];
    __shared__ float s_e4m3[256];
    __shared__ float s_e2m1[16];
    __shared__ int s_tok[32], s_slot[32];
    __shared__ float s_w[32];

    s_e4m3[tid] = fp8_e4m3_to_f32(static_cast<uint8_t>(tid));
    if (tid < 16) s_e2m1[tid] = nvfp4_e2m1_to_f32(static_cast<uint32_t>(tid));
    __syncthreads();

    const uint8_t* exp_w = down_u8 + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 2);
    const uint8_t* exp_s = down_sc + static_cast<size_t>(exp) * kQ4D * (kQ4MoeFf / 16);
    const float d_sc2 = down_sc2[exp];

    const int a_tm = tid >> 3;
    const int a_c4 = tid & 7;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const int cnt = (end - p0 < 32) ? (end - p0) : 32;
        if (tid < 32) {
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

        float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        const size_t my_mid_base = (static_cast<size_t>(s_tok[a_tm]) * kQ4TopK + s_slot[a_tm]) * kQ4MoeFf;
        const bool a_valid = (a_tm < cnt);

        for (int k0 = 0; k0 < kQ4MoeFf; k0 += 32) {
            uint32_t av0 = 0u, av1 = 0u;
            if (a_valid) {
                const float4 xv = reinterpret_cast<const float4*>(mid_in + my_mid_base + k0 + a_c4 * 4)[0];
                av0 = q4_pack_bf16x2(xv.x, xv.y);
                av1 = q4_pack_bf16x2(xv.z, xv.w);
            }
            sA[a_tm][a_c4 * 2 + 0] = av0;
            sA[a_tm][a_c4 * 2 + 1] = av1;

            if (tid < 128) {
                const int wr = tid >> 1;
                const int wblk = tid & 1;
                const int gr = bn + wr;
                const int blk = (k0 >> 4) + wblk;
                const uint2 wv = reinterpret_cast<const uint2*>(exp_w + static_cast<size_t>(gr) * (kQ4MoeFf / 2) + blk * 8)[0];
                const float sc = s_e4m3[exp_s[static_cast<size_t>(gr) * (kQ4MoeFf / 16) + blk]];
                sB[wr][wblk * 8 + 0] = q4_pack_bf16x2(s_e2m1[(wv.x >>  0) & 0xFu] * sc, s_e2m1[(wv.x >>  4) & 0xFu] * sc);
                sB[wr][wblk * 8 + 1] = q4_pack_bf16x2(s_e2m1[(wv.x >>  8) & 0xFu] * sc, s_e2m1[(wv.x >> 12) & 0xFu] * sc);
                sB[wr][wblk * 8 + 2] = q4_pack_bf16x2(s_e2m1[(wv.x >> 16) & 0xFu] * sc, s_e2m1[(wv.x >> 20) & 0xFu] * sc);
                sB[wr][wblk * 8 + 3] = q4_pack_bf16x2(s_e2m1[(wv.x >> 24) & 0xFu] * sc, s_e2m1[(wv.x >> 28) & 0xFu] * sc);
                sB[wr][wblk * 8 + 4] = q4_pack_bf16x2(s_e2m1[(wv.y >>  0) & 0xFu] * sc, s_e2m1[(wv.y >>  4) & 0xFu] * sc);
                sB[wr][wblk * 8 + 5] = q4_pack_bf16x2(s_e2m1[(wv.y >>  8) & 0xFu] * sc, s_e2m1[(wv.y >> 12) & 0xFu] * sc);
                sB[wr][wblk * 8 + 6] = q4_pack_bf16x2(s_e2m1[(wv.y >> 16) & 0xFu] * sc, s_e2m1[(wv.y >> 20) & 0xFu] * sc);
                sB[wr][wblk * 8 + 7] = q4_pack_bf16x2(s_e2m1[(wv.y >> 24) & 0xFu] * sc, s_e2m1[(wv.y >> 28) & 0xFu] * sc);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int ko = kk * 8;
                const uint32_t a0 = sA[wm + gid][ko + tid4];
                const uint32_t a1 = sA[wm + gid + 8][ko + tid4];
                const uint32_t a2 = sA[wm + gid][ko + tid4 + 4];
                const uint32_t a3 = sA[wm + gid + 8][ko + tid4 + 4];
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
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
        for (int in = 0; in < 2; ++in) {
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
