// LeanSonic — Qwen3.8-Flash-Next built-in MTP drafter (`language_model.mtp.*`) input fusion.
// The MTP decoder layer itself reuses the `kernels/qwen38_sm120.cu` kernels (same C ABI).
#include <stdint.h>
#include "include/leansonic_verified.cuh"

namespace leansonic::qwen38_mtp {

constexpr int kD = 2560;
constexpr int kHcD = 10240;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

} // namespace leansonic::qwen38_mtp

using namespace leansonic::qwen38_mtp;

// Gemma RMSNorm over `n` values (`pre_fc_norm_embedding`: 2560, `pre_fc_norm_hidden`: 10240 =
// all four hyper-connection streams together): `out = x * rsqrt(mean(x^2) + eps) * w_eff`,
// `w_eff` already `1 + w` for zero-centered checkpoints.
// Grid: `(1, 1)`, Block: `256`
extern "C" __global__ void q38_mtp_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w_eff,
    int32_t n,
    float* __restrict__ out) {
    __shared__ float smem_sq[8];
    __shared__ float smem_inv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float sq = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = x[i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_sq[lane] : 0.0f;
        tot = warp_sum(tot);
        // Constant reciprocals (no IEEE division call in SASS); other sizes use the fast path.
        const float inv_n = (n == kD) ? (1.0f / 2560.0f)
                          : (n == kHcD) ? (1.0f / 10240.0f)
                                        : __fdividef(1.0f, static_cast<float>(n));
        if (lane == 0) smem_inv = rsqrtf(tot * inv_n + 1e-6f);
    }
    __syncthreads();
    const float inv = smem_inv;
    for (int i = tid; i < n; i += 256) out[i] = x[i] * inv * w_eff[i];
}

// `hc[s, d] += e[d]` for the four streams (`fc_hidden(h_s) + fc_embedding(e)`).
// Grid: `(40, 1)`, Block: `256`
extern "C" __global__ void q38_mtp_add_bcast4(
    float* __restrict__ hc,          // [4, 2560]
    const float* __restrict__ e) {   // [2560]
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kHcD) return;
    hc[i] += e[i % kD];
}

// Greedy draft token plus its softmax probability (#306, confidence gate): `out_tok = argmax`
// (ties to the lowest id, as `q38_argmax_fast`) and `out_conf = 1 / sum_i exp(l_i - l_max)`,
// the drafter's top-1 probability, in one online-softmax pass over the `248,320` logits.
// The probability only steers how many tokens are drafted; the target's verify decides.
// Grid: `(1, 1)`, Block: `1024`
constexpr int kVocab4 = 248320 / 4;

extern "C" __global__ void q38_mtp_argmax_conf(
    const float4* __restrict__ logits4,  // [62080] (`248,320` floats)
    int32_t* __restrict__ out_tok,       // [1]
    float* __restrict__ out_conf,        // [1]
    int32_t* __restrict__ pos_ptr) {     // [1] drafter position, `+= 1`
    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    __shared__ int smem_idx[32];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float m = -1e30f;
    float sum = 0.0f;
    int best = 0;
    for (int i4 = tid; i4 < kVocab4; i4 += 1024) {
        const float4 v4 = logits4[i4];
        const float v[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (v[j] > m) {
                sum = sum * __expf(m - v[j]) + 1.0f;
                m = v[j];
                best = i4 * 4 + j;
            } else {
                sum += __expf(v[j] - m);
            }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m, o);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const float nm = fmaxf(m, om);
        sum = sum * __expf(m - nm) + os * __expf(om - nm);
        if (om > m || (om == m && oi < best)) best = oi;
        m = nm;
    }
    if (lane == 0) {
        smem_max[warp_id] = m;
        smem_sum[warp_id] = sum;
        smem_idx[warp_id] = best;
    }
    __syncthreads();
    if (warp_id == 0) {
        m = smem_max[lane];
        sum = smem_sum[lane];
        best = smem_idx[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xFFFFFFFFu, m, o);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const float nm = fmaxf(m, om);
            sum = sum * __expf(m - nm) + os * __expf(om - nm);
            if (om > m || (om == m && oi < best)) best = oi;
            m = nm;
        }
        if (lane == 0) {
            *out_tok = best;
            *out_conf = __fdividef(1.0f, sum);
            *pos_ptr += 1;
        }
    }
}

// Batched prompt warm-up of the MTP KV cache (#306): `q38_mtp_rmsnorm` over `rows` vectors of
// `n` values, row `r` read at `x + r * x_stride` and written at `out + r * n`.
// Grid: `(1, rows)`, Block: `256`
extern "C" __global__ void q38_mtp_rmsnorm_rows(
    const float* __restrict__ x,
    const float* __restrict__ w_eff,
    int32_t n,
    int32_t x_stride,
    float* __restrict__ out) {
    __shared__ float smem_sq[8];
    __shared__ float smem_inv;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + static_cast<size_t>(blockIdx.y) * x_stride;
    float* outr = out + static_cast<size_t>(blockIdx.y) * n;
    float sq = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = xr[i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) smem_sq[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 8) ? smem_sq[lane] : 0.0f;
        tot = warp_sum(tot);
        const float inv_n = (n == kD) ? (1.0f / 2560.0f)
                          : (n == kHcD) ? (1.0f / 10240.0f)
                                        : __fdividef(1.0f, static_cast<float>(n));
        if (lane == 0) smem_inv = rsqrtf(tot * inv_n + 1e-6f);
    }
    __syncthreads();
    const float inv = smem_inv;
    for (int i = tid; i < n; i += 256) outr[i] = xr[i] * inv * w_eff[i];
}

// `hc[r, s, d] += e[r, d]` for `rows` rows of four streams.
// Grid: `(40, rows)`, Block: `256`
extern "C" __global__ void q38_mtp_add_bcast4_rows(
    float* __restrict__ hc,          // [rows, 4, 2560]
    const float* __restrict__ e) {   // [rows, 2560]
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kHcD) return;
    const size_t r = blockIdx.y;
    hc[r * kHcD + i] += e[r * kD + i % kD];
}
