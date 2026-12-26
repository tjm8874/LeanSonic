// Copyright (c) 2026 LeanSonic Contributors
// SPDX-License-Identifier: MIT
//
// Clean-room MIT CUDA kernels for MemT GDN-2 Persistent External Memory on NVIDIA Blackwell (sm_120a).
// Implements the 3-stream (xq, xk, xv) Global Attention read/write/write-gate equations:
//   - State layout: [H, DV=128, DK=128] FP32 (wire-compatible with portable 12.58 MB memory_state.safetensors)
//   - Zero stack spills (STACK: 0), zero CALL.REL.NOINC, zero LDG.E.U8.

#ifndef __CUDACC_RTC__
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

constexpr int kMemD = leansonic::verified::kInk2MemD1520;
constexpr int kMemHD = leansonic::verified::kInk2MemHd1520;
constexpr float kMemEps = leansonic::verified::kInk2MemEps1520;
constexpr float kMemSoftcap = leansonic::verified::kInk2MemSoftcap1520;
constexpr float kInvSqrt128 = leansonic::verified::kInk2InvSqrt128_1520; // 1.0f / sqrt(128.0f)

__device__ __forceinline__ float memt_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float memt_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float memt_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float memt_log(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * 0.6931471805599453f;
}

__device__ __forceinline__ float memt_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float memt_bf16_lo(uint32_t pair) {
    return __int_as_float((pair & 0xFFFFu) << 16);
}

__device__ __forceinline__ float memt_bf16_hi(uint32_t pair) {
    return __int_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ float memt_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float memt_sigmoid(float x) {
    return memt_rcp(1.0f + memt_exp(-x));
}

__device__ __forceinline__ float memt_logsigmoid(float x) {
    if (x >= 0.0f) {
        return -memt_log(1.0f + memt_exp(-x));
    } else {
        return x - memt_log(1.0f + memt_exp(x));
    }
}

__device__ __forceinline__ float memt_softplus(float x) {
    if (x > 20.0f) {
        return x;
    } else if (x < -20.0f) {
        return memt_exp(x);
    } else {
        return memt_log(1.0f + memt_exp(x));
    }
}

} // namespace

// 1. FP32 RMSNorm of `inp_base[src_c, b, 2304]` with BF16 `gamma_pairs[src_c, 1152]`
//    -> `out_f32[dst_c, b, 2304]`.
//    Grid: (B, count), Block: 256.
extern "C" __global__ void ink2_memt_rmsnorm_f32(
    const float* __restrict__ inp_base,            // [>= src_c_off + count, B, 2304]
    const uint32_t* __restrict__ gamma_bf16_pairs, // [>= src_c_off + count, 1152]
    float* __restrict__ out_f32,                   // [count, B, 2304]
    int32_t B,
    int32_t src_c_off) {
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int dst_c = blockIdx.y;
    const int src_c = src_c_off + dst_c;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* inp = inp_base + (static_cast<size_t>(src_c) * B + b) * kMemD;
    const uint32_t* gamma = gamma_bf16_pairs + static_cast<size_t>(src_c) * (kMemD / 2);
    float* dst = out_f32 + (static_cast<size_t>(dst_c) * B + b) * kMemD;

    // 2304 floats = 576 float4s; 256 threads -> each thread processes 2 or 3 float4s (9 floats max)
    float sq = 0.0f;
    for (int i = tid; i < kMemD / 4; i += 256) {
        float4 v = reinterpret_cast<const float4*>(inp)[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = memt_warp_sum(sq);
    if (lane == 0) smem_red[warp_id] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_red[w];
        smem_red[0] = memt_rsqrt(total * (1.0f / static_cast<float>(kMemD)) + kMemEps);
    }
    __syncthreads();
    const float inv = smem_red[0];

    for (int i = tid; i < kMemD / 4; i += 256) {
        float4 v = reinterpret_cast<const float4*>(inp)[i];
        uint2 gp = reinterpret_cast<const uint2*>(gamma)[i];
        float4 o;
        o.x = v.x * inv * memt_bf16_lo(gp.x);
        o.y = v.y * inv * memt_bf16_hi(gp.x);
        o.z = v.z * inv * memt_bf16_lo(gp.y);
        o.w = v.w * inv * memt_bf16_hi(gp.y);
        reinterpret_cast<float4*>(dst)[i] = o;
    }
}

// 2. Vectorized BF16-weight x FP32-activation GEMM/GEMV:
//    Y[b, n] = sum_{k=0}^{K-1} X[b, x_col_off + k] * bf16(W[n, k])
//    Requires K % 8 == 0 (holds for K=2304 and K=128).
//    Grid: (ceil(N / 8), B), Block: 256 (8 warps, 1 warp per output row).
extern "C" __global__ void ink2_memt_bf16_gemm_f32(
    const float* __restrict__ x_base,      // [B, x_stride]
    const uint32_t* __restrict__ w_bf16,   // [N, K/2] packed BF16 pairs
    float* __restrict__ y_base,            // [B, y_stride]
    int32_t N,
    int32_t K,
    int32_t x_stride,
    int32_t x_col_off,
    int32_t y_stride) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp_id;
    const int b = blockIdx.y;
    if (n >= N) return;

    const float* x_row = x_base + static_cast<size_t>(b) * x_stride + x_col_off;
    const uint32_t* w_row = w_bf16 + static_cast<size_t>(n) * (K >> 1);

    const int k8 = K >> 3; // number of 8-element chunks (uint4 = 8 BF16, 2 x float4 = 8 FP32)
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 wp = reinterpret_cast<const uint4*>(w_row)[i];
        float4 x0 = reinterpret_cast<const float4*>(x_row)[i * 2];
        float4 x1 = reinterpret_cast<const float4*>(x_row)[i * 2 + 1];
        acc = fmaf(x0.x, memt_bf16_lo(wp.x), acc);
        acc = fmaf(x0.y, memt_bf16_hi(wp.x), acc);
        acc = fmaf(x0.z, memt_bf16_lo(wp.y), acc);
        acc = fmaf(x0.w, memt_bf16_hi(wp.y), acc);
        acc = fmaf(x1.x, memt_bf16_lo(wp.z), acc);
        acc = fmaf(x1.y, memt_bf16_hi(wp.z), acc);
        acc = fmaf(x1.z, memt_bf16_lo(wp.w), acc);
        acc = fmaf(x1.w, memt_bf16_hi(wp.w), acc);
    }
    acc = memt_warp_sum(acc);
    if (lane == 0) {
        y_base[static_cast<size_t>(b) * y_stride + n] = acc;
    }
}

// 3. MemT Read Epilogue:
//    - L2-normalizes q[b, qh, 0..127]
//    - Computes r[b, qh, v] = (sum_k qn[b, qh, k] * state[st_h, v, k]) / sqrt(128)
//      with 100% coalesced float4 loads across state[st_h, v, 0..127]
//    - RMSNorm(r, norm_w) * 2.0 * tanh(silu(g_proj) / 2.0) -> mem_out[b, qh*128 + v]
//    Grid: (QH=24, B), Block: 128 (4 warps).
extern "C" __global__ void ink2_memt_read_epilogue_f32(
    const float* __restrict__ qg_base,     // [B, qg_stride] (first QH*128 is q)
    const float* __restrict__ g_proj_base, // [B, QH*128]
    const float* __restrict__ state_base,  // [H, 128, 128] ([H, dv, dk])
    const float* __restrict__ norm_w,      // [128]
    float* __restrict__ mem_out,           // [B, QH*128]
    int32_t qh_count,
    int32_t mem_heads,
    int32_t qg_stride) {
    __shared__ float smem_q[kMemHD];
    __shared__ float smem_r[kMemHD];
    __shared__ float smem_red[4];

    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* q_ptr = qg_base + static_cast<size_t>(b) * qg_stride + qh * kMemHD;
    const float qv = q_ptr[tid];
    float q_sq = memt_warp_sum(qv * qv);
    if (lane == 0) smem_red[warp_id] = q_sq;
    __syncthreads();
    if (tid == 0) {
        float s = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        smem_red[0] = memt_rsqrt(s + kMemEps);
    }
    __syncthreads();
    smem_q[tid] = qv * smem_red[0];
    __syncthreads();

    // Coalesced matrix-vector: 4 warps each process 32 rows of v (v = warp_id, warp_id+4, ...).
    // Each lane reads 4 contiguous k elements (float4) from state[st_h, v, lane*4..lane*4+3].
    const int rep = qh_count / mem_heads;
    const int st_h = qh / rep;
    const float* st_head = state_base + static_cast<size_t>(st_h) * (kMemHD * kMemHD);
    const float4 q4 = reinterpret_cast<const float4*>(smem_q)[lane];

    for (int v = warp_id; v < kMemHD; v += 4) {
        const float4 s4 = reinterpret_cast<const float4*>(st_head + v * kMemHD)[lane];
        float dot = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
        dot = memt_warp_sum(dot);
        if (lane == 0) {
            smem_r[v] = dot * kInvSqrt128;
        }
    }
    __syncthreads();

    // RMSNorm(r) * norm_w * 2.0 * tanh(silu(g_proj) / 2.0)
    const float rv = smem_r[tid];
    float r_sq = memt_warp_sum(rv * rv);
    if (lane == 0) smem_red[warp_id] = r_sq;
    __syncthreads();
    if (tid == 0) {
        float s = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        smem_red[0] = memt_rsqrt(s * (1.0f / static_cast<float>(kMemHD)) + kMemEps);
    }
    __syncthreads();

    const float r_norm = rv * smem_red[0] * norm_w[tid];
    const size_t out_idx = static_cast<size_t>(b) * (qh_count * kMemHD) + qh * kMemHD + tid;
    const float gt = g_proj_base[out_idx];
    const float gate = gt * memt_sigmoid(gt);
    const float out_val = r_norm * kMemSoftcap * memt_tanh(gate * (1.0f / kMemSoftcap));
    mem_out[out_idx] = out_val;
}

// 4. Vectorized in-place add: dst[i] += src[i] for n floats (n % 4 == 0).
//    Grid: (ceil(n / 1024), 1), Block: 256.
extern "C" __global__ void ink2_memt_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int32_t n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (idx < n4) {
        float4 d = reinterpret_cast<const float4*>(dst)[idx];
        float4 s = reinterpret_cast<const float4*>(src)[idx];
        d.x += s.x;
        d.y += s.y;
        d.z += s.z;
        d.w += s.w;
        reinterpret_cast<float4*>(dst)[idx] = d;
    }
}

// 5. Exact Gated Delta Rule state update in conflict-free padded SMEM ([128][129]):
//    For t = 0..L-1:
//      u = l2(k[t, h]) * exp(0.5 * logsigmoid(b[t, h]))
//      val = sigmoid(w[t, h]) * v[t, h]
//      decay = exp(-exp(decay_scale_log[h]) * softplus(fd[t, h] + decay_bias[h]))
//      if (max_decay < 1.0f) decay = min(decay, max_decay)
//      S[v, k] <- S[v, k] * decay[k]
//      erase[v] = sum_k u[k] * S[v, k]
//      S[v, k] <- S[v, k] + u[k] * (val[v] - erase[v])
//    Optional Frobenius plasticity guard (max_head_norm > 0.0f).
//    Dynamic SMEM required: (128 * 129 + 128 * 3 + 4) * 4 = 67,596 bytes (66.0 KiB < 99 KiB SM120 limit).
//    Grid: (H, 1), Block: 128 (4 warps).
extern "C" __global__ void ink2_memt_write_update_f32(
    const float* __restrict__ kbf_base,        // [L, 2*KW + 128]
    const float* __restrict__ vw_base,         // [L, 2*KW]
    const float* __restrict__ fd_base,         // [L, KW]
    const float* __restrict__ decay_bias,      // [KW]
    const float* __restrict__ decay_scale_log, // [H]
    float* __restrict__ state_base,            // [H, 128, 128] (in-place update)
    int32_t L,
    int32_t mem_heads,
    float max_decay,
    float max_head_norm) {
    extern __shared__ float smem[];
    // Padded 128 x 129 matrix (stride 129 eliminates 32-way bank conflicts when thread v sweeps k!)
    float* smem_s = smem;                         // 128 * 129 = 16512 floats
    float* smem_u = smem_s + 128 * 129;           // 128 floats
    float* smem_val = smem_u + 128;               // 128 floats
    float* smem_dec = smem_val + 128;             // 128 floats
    float* smem_red = smem_dec + 128;             // 4 floats

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int kw = mem_heads * kMemHD;
    const int kbf_stride = 2 * kw + kMemHD;
    const int vw_stride = 2 * kw;
    const float dscale = memt_exp(decay_scale_log[h]);
    const float dbias = decay_bias[h * kMemHD + tid];

    float* st_head = state_base + static_cast<size_t>(h) * (kMemHD * kMemHD);

    // Load state[h, 0..127, 0..127] into smem_s[v * 129 + k] coalesced along k
    for (int v = 0; v < kMemHD; ++v) {
        smem_s[v * 129 + tid] = st_head[v * kMemHD + tid];
    }
    __syncthreads();

    for (int t = 0; t < L; ++t) {
        const float* kbf_t = kbf_base + static_cast<size_t>(t) * kbf_stride;
        const float* vw_t = vw_base + static_cast<size_t>(t) * vw_stride;
        const float* fd_t = fd_base + static_cast<size_t>(t) * kw;

        const float kv = kbf_t[h * kMemHD + tid];
        const float bv = kbf_t[kw + h * kMemHD + tid];
        const float vv = vw_t[h * kMemHD + tid];
        const float wv = vw_t[kw + h * kMemHD + tid];
        const float fv = fd_t[h * kMemHD + tid];

        float k_sq = memt_warp_sum(kv * kv);
        if (lane == 0) smem_red[warp_id] = k_sq;
        __syncthreads();
        if (tid == 0) {
            float s = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            smem_red[0] = memt_rsqrt(s + kMemEps);
        }
        __syncthreads();

        const float kn = kv * smem_red[0];
        smem_u[tid] = kn * memt_exp(0.5f * memt_logsigmoid(bv));
        smem_val[tid] = memt_sigmoid(wv) * vv;
        float dec = memt_exp(-dscale * memt_softplus(fv + dbias));
        if (max_decay < 1.0f) {
            dec = fminf(dec, max_decay);
        }
        smem_dec[tid] = dec;
        __syncthreads();

        // Thread tid owns row v = tid: conflict-free sweep over k = 0..127
        float* row = smem_s + tid * 129;
        float erase = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < kMemHD; ++k) {
            float s_vk = row[k] * smem_dec[k];
            row[k] = s_vk;
            erase = fmaf(smem_u[k], s_vk, erase);
        }
        const float delta = smem_val[tid] - erase;
        #pragma unroll 4
        for (int k = 0; k < kMemHD; ++k) {
            row[k] = fmaf(smem_u[k], delta, row[k]);
        }
        __syncthreads();
    }

    // Optional Frobenius plasticity guard (max_head_norm > 0.0f)
    float norm_scale = 1.0f;
    if (max_head_norm > 0.0f) {
        const float* row = smem_s + tid * 129;
        float row_sq = 0.0f;
        for (int k = 0; k < kMemHD; ++k) {
            row_sq = fmaf(row[k], row[k], row_sq);
        }
        float w_sq = memt_warp_sum(row_sq);
        if (lane == 0) smem_red[warp_id] = w_sq;
        __syncthreads();
        if (tid == 0) {
            float total_sq = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
            float inv_nrm = memt_rsqrt(total_sq + kMemEps);
            smem_red[0] = fminf(1.0f, max_head_norm * inv_nrm);
        }
        __syncthreads();
        norm_scale = smem_red[0];
    }

    // Store smem_s back to state[h, 0..127, 0..127] coalesced along k
    for (int v = 0; v < kMemHD; ++v) {
        st_head[v * kMemHD + tid] = smem_s[v * 129 + tid] * norm_scale;
    }
}

// 6. Stage-1 Neural Write-Gate probe:
//    out_probs[t] = sigmoid(mean_{j=0}^{KW-1} w[t, j]) where w = vw[t, KW..2*KW].
//    Grid: (B, 1), Block: 256.
extern "C" __global__ void ink2_memt_wg_prob_f32(
    const float* __restrict__ vw_base, // [B, 2*KW]
    float* __restrict__ out_probs,     // [B]
    int32_t kw) {
    __shared__ float smem_red[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* w_ptr = vw_base + static_cast<size_t>(b) * (2 * kw) + kw;
    float acc = 0.0f;
    for (int i = tid; i < kw; i += 256) {
        acc += w_ptr[i];
    }
    acc = memt_warp_sum(acc);
    if (lane == 0) smem_red[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_red[w];
        out_probs[b] = memt_sigmoid(total * memt_rcp(static_cast<float>(kw)));
    }
}
