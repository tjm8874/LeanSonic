// LeanSonic — Qwen3.8-Flash-Next built-in MTP drafter (`language_model.mtp.*`) input fusion.
// The MTP decoder layer itself reuses the `kernels/qwen38_sm120.cu` kernels (same C ABI).
#include <stdint.h>
#include "include/leansonic_verified.cuh"

namespace leansonic::qwen38_mtp {

constexpr int kD = leansonic::verified::kQ38MtpD1565;
constexpr int kHcD = leansonic::verified::kQ38MtpHcD1565;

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
constexpr int kVocab4 = leansonic::verified::kQ38MtpVocab4_1565;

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

// Compact draft vocabulary (#306 Step 2): the MTP head's logits for `n_rows` selected vocabulary
// rows only (`y[j] = lm_head[row_ids[j]] . x`), straight from the shared Q4 `lm_head`
// (`[vocab, 80]` group-32 nibbles, `[vocab, 40]` BF16 scale/bias pairs). One warp per row.
// Grid: `(ceil(n_rows / 8), 1)`, Block: `256`
extern "C" __global__ void q38_mtp_q4_gemv_rows(
    const uint4* __restrict__ w_u128,      // [vocab, 80]
    const uint32_t* __restrict__ sc_u32,   // [vocab, 40]
    const uint32_t* __restrict__ bi_u32,   // [vocab, 40]
    const float4* __restrict__ x4,         // [640]
    const int32_t* __restrict__ row_ids,   // [n_rows]
    int32_t n_rows,
    float* __restrict__ y) {               // [n_rows]
    constexpr int kGroups = leansonic::verified::kQ38MtpGroups32_1565;       // 80
    // `x` staged at a stride of 9 `float4`s per group (the 9th holds the group sum), so the 32
    // lanes of a warp, one group each, read distinct banks.
    __shared__ float4 smem_x9[kGroups * 9];  // 11,520 B
    const int tid = threadIdx.x;
    const int sub = tid & 7;
    for (int g0 = 0; g0 < kGroups; g0 += 32) {
        const int g = g0 + (tid >> 3);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < kGroups) {
            v = x4[g * 8 + sub];
            smem_x9[g * 9 + sub] = v;
        }
        float s = (v.x + v.y) + (v.z + v.w);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (g < kGroups && sub == 0) smem_x9[g * 9 + 8] = make_float4(s, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int j = blockIdx.x * 8 + warp_id;
    if (j >= n_rows) return;
    const size_t r = static_cast<size_t>(row_ids[j]);
    float acc = 0.0f;
    for (int g = lane; g < kGroups; g += 32) {
        const uint4 pk = w_u128[r * kGroups + g];
        const uint32_t sp = sc_u32[r * (kGroups / 2) + (g >> 1)];
        const uint32_t bp = bi_u32[r * (kGroups / 2) + (g >> 1)];
        const float sc = __uint_as_float(((g & 1) ? (sp >> 16) : (sp & 0xFFFFu)) << 16);
        const float bi = __uint_as_float(((g & 1) ? (bp >> 16) : (bp & 0xFFFFu)) << 16);
        const float4* xg = smem_x9 + g * 9;
        const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 x0 = xg[q * 2];
            const float4 x1 = xg[q * 2 + 1];
            const uint32_t w = words[q];
            a0 = __fmaf_rn(static_cast<float>(w & 0xFu), x0.x, a0);
            a1 = __fmaf_rn(static_cast<float>((w >> 4) & 0xFu), x0.y, a1);
            a2 = __fmaf_rn(static_cast<float>((w >> 8) & 0xFu), x0.z, a2);
            a3 = __fmaf_rn(static_cast<float>((w >> 12) & 0xFu), x0.w, a3);
            a0 = __fmaf_rn(static_cast<float>((w >> 16) & 0xFu), x1.x, a0);
            a1 = __fmaf_rn(static_cast<float>((w >> 20) & 0xFu), x1.y, a1);
            a2 = __fmaf_rn(static_cast<float>((w >> 24) & 0xFu), x1.z, a2);
            a3 = __fmaf_rn(static_cast<float>((w >> 28) & 0xFu), x1.w, a3);
        }
        acc += __fmaf_rn((a0 + a1) + (a2 + a3), sc, bi * xg[8].x);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[j] = acc;
}

// Argmax and top-1 probability over the compact logits: `out_tok = row_ids[argmax]` (ties to the
// lowest position) and `out_conf` = softmax probability within the compact vocabulary.
// Grid: `(1, 1)`, Block: `1024`
extern "C" __global__ void q38_mtp_argmax_conf_rows(
    const float* __restrict__ y,          // [n_rows]
    const int32_t* __restrict__ row_ids,  // [n_rows]
    int32_t n_rows,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_conf,
    int32_t* __restrict__ pos_ptr) {
    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    __shared__ int smem_idx[32];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float m = -1e30f;
    float sum = 0.0f;
    int best = 0;
    for (int i = tid; i < n_rows; i += 1024) {
        const float v = y[i];
        if (v > m) {
            sum = sum * __expf(m - v) + 1.0f;
            m = v;
            best = i;
        } else {
            sum += __expf(v - m);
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
            *out_tok = row_ids[best];
            *out_conf = __fdividef(1.0f, sum);
            *pos_ptr += 1;
        }
    }
}
